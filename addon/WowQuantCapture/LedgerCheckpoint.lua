-- An exact, bounded suffix of the native ForeverProfiteer transaction list.
local MAX_BYTES = 12000
local TAIL_ROWS = 48
local ESCAPES = {['"']='\\"', ['\\']='\\\\', ['\b']='\\b', ['\f']='\\f',
                 ['\n']='\\n', ['\r']='\\r', ['\t']='\\t'}

local function quote(value)
    return '"' .. value:gsub('[%z\1-\31"\\]', function(ch)
        return ESCAPES[ch] or string.format("\\u%04x", ch:byte())
    end) .. '"'
end

local function integer(value, minimum)
    return type(value) == "number" and value >= minimum and value < 10^15 and value == math.floor(value)
end

local function encode(value, depth, allowFraction)
    if depth > 8 or (issecretvalue and issecretvalue(value)) then return nil end
    local kind = type(value)
    if kind == "string" then return quote(value) end
    if kind == "number" and integer(value, -10^15 + 1) then return string.format("%.0f", value) end
    if kind == "number" and allowFraction and value == value and math.abs(value) < 10^15 then
        return string.format("%.17g", value)
    end
    if kind == "boolean" then return tostring(value) end
    if kind ~= "table" then return nil end
    local names, members = {}, {}
    for key, member in pairs(value) do
        local name = key
        if type(key) == "number" and integer(key, 0) then name = string.format("%.0f", key) end
        if type(name) ~= "string" or members[name] ~= nil then return nil end
        local encoded = encode(member, depth + 1, allowFraction)
        if encoded == nil then return nil end
        names[#names + 1] = name
        members[name] = encoded
    end
    table.sort(names)
    local parts = {}
    for _, key in ipairs(names) do parts[#parts + 1] = quote(key) .. ":" .. members[key] end
    return "{" .. table.concat(parts, ",") .. "}"
end

local OWNED_FIELDS = {"auctionID","item","quantity","status","unitPrice","total","rawBuyout","timeLeft","endsAt"}

function WowQuantOwnedCheckpointBody(owner, saved, raw, confirmations)
    local native = {}
    for key, value in pairs(raw) do
        if key ~= "rows" then native[key] = value end
    end
    native.rows = {}
    for _, row in ipairs(raw.rows) do
        local packed = {}
        for index, key in ipairs(OWNED_FIELDS) do packed[index] = row[key] end
        native.rows[#native.rows + 1] = packed
    end
    return encode({owner=owner,saved=saved,raw=native,confirmations=confirmations}, 0)
end

local function isLabel(value)
    return type(value) == "string" and value ~= "" and not value:find("[|\n]")
end

function WowQuantLedgerCheckpoint(transactions, name, realm, house, stamp)
    if type(transactions) ~= "table" or #transactions > 50000 or not isLabel(name) or not isLabel(realm)
        or not integer(house, 1) or not integer(stamp, 1) then return nil end
    -- The prefix hash detects corrections, reorderings, and truncation outside the suffix.
    local encoded, checksums, a, b = {}, {[0]=1}, 1, 0
    for index, transaction in ipairs(transactions) do
        if type(transaction) ~= "table" then return nil end
        local row = encode(transaction, 0)
        if not row then return nil end
        row = row .. "\n"
        encoded[index] = row
        for pos=1,#row do
            a = (a + row:byte(pos)) % 65521
            b = (b + a) % 65521
        end
        checksums[index] = b * 65536 + a
    end
    if #encoded ~= #transactions then return nil end
    local identity = table.concat({"WQ1", name, realm, house, "ledger_checkpoint_v1", stamp, ""}, "|")
    local total = #transactions
    for prefix=math.max(0,total-TAIL_ROWS),total do
        local header = table.concat({total, prefix, string.format("%.0f", checksums[prefix])}, ",")
        local suffix = table.concat(encoded, "", prefix + 1, total)
        if #identity + #header + 1 + #suffix <= MAX_BYTES then
            if prefix == total and total > 0 then return nil end
            return identity .. header .. "\n" .. suffix
        end
    end
end

local MAX_AUCTION_JOURNAL_ROWS = 48
local MAX_AUCTION_JOURNAL_BYTES = 6000
local MAX_AUCTION_JOURNAL_RING = 2000

local function encodeAuctionEvent(event, name, realm, house)
    local same = event.character==name and event.realm==realm and event.house==house
    local row = {}
    for key,value in pairs(event) do
        if key~="epoch" and key~="seq" and (not same or (key~="character" and key~="realm" and key~="house")) then
            row[key] = value
        end
    end
    if same then row.currentScope = true end
    return encode(row,0,true)
end

-- Native sequence identities are recoverable from the contiguous suffix header.
function WowQuantAuctionJournalCheckpoint(events, name, realm, house, stamp)
    if type(events) ~= "table" or #events == 0 or not isLabel(name) or not isLabel(realm)
        or not integer(house,1) or not integer(stamp,1) then return nil end
    local latest = events[#events]
    if not integer(latest.epoch,1) or not integer(latest.seq,1) then return nil end
    local rows, size = {}, 0
    for i=#events,math.max(1,#events-(MAX_AUCTION_JOURNAL_ROWS-1)),-1 do
        local event = events[i]
        if event.epoch ~= latest.epoch or event.seq ~= latest.seq - (#events-i) then break end
        local body = encodeAuctionEvent(event, name, realm, house)
        if not body or size + #body + 1 > MAX_AUCTION_JOURNAL_BYTES then break end
        rows[#rows+1] = body
        size = size + #body + 1
    end
    if #rows == 0 then return nil end
    local identity = table.concat({"WQ1",name,realm,house,"auction_journal_v1",stamp,
        latest.epoch .. "," .. (latest.seq-#rows+1) .. "," .. latest.seq}, "|")
    local ordered = {identity}
    for i=#rows,1,-1 do ordered[#ordered+1] = rows[i] end
    return table.concat(ordered,"\n")
end

-- Re-emit an exact, bounded, contiguous prefix of a requested native range.
function WowQuantAuctionJournalReplay(events, name, realm, house, stamp, epoch, first, last)
    if type(events) ~= "table" or #events == 0 or not isLabel(name) or not isLabel(realm)
        or not integer(house,1) or not integer(stamp,1)
        or not integer(epoch,1) or not integer(first,1) or not integer(last,1)
        or first > last or last - first + 1 > MAX_AUCTION_JOURNAL_RING then
        return nil, "invalid_request"
    end
    local latest = events[#events]
    if type(latest) ~= "table" or not integer(latest.epoch,1) or not integer(latest.seq,1) then
        return nil, "invalid_ring"
    end
    if latest.epoch ~= epoch then return nil, "epoch_mismatch" end
    if last > latest.seq then return nil, "range_out_of_bounds" end
    local startIdx
    local guess = #events - (latest.seq - first)
    if guess >= 1 and guess <= #events and type(events[guess]) == "table"
        and events[guess].epoch == epoch and events[guess].seq == first then
        startIdx = guess
    else
        for i=#events,1,-1 do
            local event = events[i]
            if type(event) == "table" and event.epoch == epoch then
                if event.seq == first then
                    startIdx = i
                    break
                elseif type(event.seq) == "number" and event.seq < first then
                    break
                end
            end
        end
    end
    if not startIdx then return nil, "range_evicted" end
    local span = last - first
    local prevAt = 0
    for offset=0,span do
        local event = events[startIdx + offset]
        if type(event) ~= "table" or event.epoch ~= epoch or event.seq ~= first + offset then
            return nil, "range_incomplete"
        end
        if type(event.kind) ~= "string" or event.kind == ""
            or not integer(event.at,1) or event.at > stamp or event.at < prevAt then
            return nil, "invalid_event"
        end
        prevAt = event.at
    end
    local rows, size = {}, 0
    local limit = math.min(span, MAX_AUCTION_JOURNAL_ROWS - 1)
    for offset=0,limit do
        local body = encodeAuctionEvent(events[startIdx + offset], name, realm, house)
        if not body then
            if #rows == 0 then return nil, "encode_failed" end
            break
        end
        if size + #body + 1 > MAX_AUCTION_JOURNAL_BYTES then break end
        rows[#rows+1] = body
        size = size + #body + 1
    end
    if #rows == 0 then return nil, "row_too_large" end
    local emittedLast = first + #rows - 1
    local identity = table.concat({"WQ1",name,realm,house,"auction_journal_replay_v1",stamp,
        epoch .. "," .. first .. "," .. emittedLast}, "|")
    local ordered = {identity}
    for i=1,#rows do ordered[#ordered+1] = rows[i] end
    local wire = table.concat(ordered,"\n")
    if #wire > MAX_BYTES then return nil, "packet_too_large" end
    return wire, emittedLast
end
