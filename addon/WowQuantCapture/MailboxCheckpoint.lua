-- A complete inbox, attachment layout, and wallet from the same observation.
local function uint(value, minimum)
    return type(value) == "number" and value >= minimum and value < 10^15 and value == math.floor(value)
end

local function label(value)
    return type(value) == "string" and value ~= "" and not value:find("[|\n]")
end

function WowQuantMailboxCheckpoint(mail, counts)
    if type(mail) ~= "table" or type(counts) ~= "table" or mail.complete ~= true
        or not (label(mail.character) and label(mail.realm) and uint(mail.house, 1) and uint(mail.at, 1))
        or not (uint(mail.total, 0) and mail.loaded == mail.total and mail.total <= 500)
        or not (uint(mail.money, 0) and uint(mail.ahMoney, 0) and mail.ahMoney <= mail.money)
        or not (uint(mail.wallet_cash, 0) and uint(mail.wallet_revision, 0))
        or type(mail.buyerLetters) ~= "table" then
        return nil
    end
    if mail.loaded == 0 and (next(counts) or mail.money ~= 0) then return nil end
    local ids, totals = {}, {}
    for item, quantity in pairs(counts) do
        if not (uint(item, 1) and uint(quantity, 1)) then return nil end
        ids[#ids + 1] = item
    end
    table.sort(ids)
    for _, item in ipairs(ids) do totals[#totals + 1] = item .. "," .. counts[item] end
    local seen, classified = {}, {}
    local function attachmentRows(letters)
        local encoded = {}
        for _, letter in ipairs(letters) do
            if type(letter) ~= "table" or not uint(letter.index, 1) or letter.index > mail.loaded
                or type(letter.attachments) ~= "table" or #letter.attachments == 0 then return nil end
            for _, attachment in ipairs(letter.attachments) do
                if type(attachment) ~= "table" or not uint(attachment.slot, 1) or attachment.slot > 16
                    or not uint(attachment.item, 1) or not uint(attachment.quantity, 1) then return nil end
                local key = letter.index .. ":" .. attachment.slot
                if seen[key] then return nil end
                seen[key] = true
                classified[attachment.item] = (classified[attachment.item] or 0) + attachment.quantity
                if classified[attachment.item] > (counts[attachment.item] or 0) then return nil end
                encoded[#encoded + 1] = table.concat({letter.index, attachment.slot, attachment.item, attachment.quantity}, ",")
            end
        end
        return table.concat(encoded,";")
    end
    local slots = attachmentRows(mail.buyerLetters)
    local returns = attachmentRows(mail.returnLetters or {})
    if slots == nil or returns == nil then return nil end
    local identity = table.concat({"WQ1", mail.character, mail.realm, mail.house, "mail_checkpoint_v1", mail.at}, "|")
    local head = table.concat({mail.loaded, mail.money, mail.ahMoney, mail.wallet_cash, mail.wallet_revision}, ",")
    local packet = identity .. "|" .. head .. "\n" .. table.concat(totals,";") .. "\n" .. slots
    if returns ~= "" then packet = packet .. "\n" .. returns end
    if #packet <= 12000 then return packet end
end
