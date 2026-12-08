-- Candidate encoder for the existing paged CharacterFeed strip.
-- Pure encoder for the quote publisher and offline replay.
local MAX_PACKET_BYTES = 12000
local PAGE_ITEMS = 25

local function uint(value, minimum)
    return type(value) == "number" and value >= minimum and value < 10^15 and value == math.floor(value)
end

local function safeLabel(value)
    return type(value) == "string" and not value:find("[|\n]")
end

local function ownershipFlags(tier)
    if type(tier) ~= "table" or not uint(tier.price, 1) or not uint(tier.qty, 1)
        or type(tier.unbuyable) ~= "boolean" or tier.ownershipSafe ~= true
        or type(tier.containsOwnerItem) ~= "boolean" or type(tier.containsAccountItem) ~= "boolean"
        or tier.own ~= (tier.unbuyable and tier.qty or 0)
        or ((tier.containsOwnerItem or tier.containsAccountItem) and not tier.unbuyable) then
        return nil
    end
    return 2 + (tier.unbuyable and 1 or 0) + (tier.containsOwnerItem and 4 or 0)
        + (tier.containsAccountItem and 8 or 0)
end

local ID_DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"

local function encodeAuctionDelta(delta)
    local value, encoded = math.abs(delta), ""
    repeat
        local index = value % 36 + 1
        encoded = ID_DIGITS:sub(index, index) .. encoded
        value = math.floor(value / 36)
    until value == 0
    return (delta < 0 and "-" or "") .. encoded
end

local function encodeItemBook(book, item, offset, hasRealm)
    local key = book.itemKey
    if book.variant ~= false or type(key) ~= "table" or key.itemID ~= item
        or key.itemSuffix ~= 0 or key.battlePetSpeciesID ~= 0 or not uint(key.itemLevel, 0)
        or not uint(book.unresolvedGroupedItemQuantity, 0) then return nil end

    local ids, typeIndices, linkIndices = {}, {}, {}
    local rows, types, links = {}, {}, {}
    local unresolvedTotal, previousAuction = 0, 0
    for _, tier in ipairs(book.tiers) do
        local flags = ownershipFlags(tier)
        if not flags or not uint(tier.auctionID, 1) or ids[tier.auctionID]
            or tier.auctionCount ~= 1 or tier.indivisible ~= true
            or (tier.stack ~= nil and not uint(tier.stack, 1))
            or not uint(tier.unresolvedQuantity, 0)
            or tier.groupedResult ~= (tier.unresolvedQuantity > 0)
            or (tier.groupedResult and (tier.qty ~= 1 or tier.stack ~= 1))
            or (tier.link ~= nil and (type(tier.link) ~= "string" or tier.link == "")) then return nil end
        ids[tier.auctionID] = true
        unresolvedTotal = unresolvedTotal + tier.unresolvedQuantity

        local linkIndex = 0
        if tier.link then
            linkIndex = linkIndices[tier.link]
            if not linkIndex then
                links[#links + 1] = tier.link:gsub(".", function(byte) return string.format("%02x", byte:byte()) end)
                linkIndex = #links
                linkIndices[tier.link] = linkIndex
            end
        end
        local template = table.concat({tier.price, tier.qty, flags, tier.stack or 0, tier.unresolvedQuantity, linkIndex}, ",")
        local index = typeIndices[template]
        if not index then
            types[#types + 1] = template
            index = #types
            typeIndices[template] = index
        end
        rows[#rows + 1] = encodeAuctionDelta(tier.auctionID - previousAuction) .. "," .. index
        previousAuction = tier.auctionID
    end
    if unresolvedTotal ~= book.unresolvedGroupedItemQuantity then return nil end

    -- Keep each auction ID and its order. Repeated row attributes and hyperlinks are sent once.
    local header = table.concat({item, offset, #book.tiers, hasRealm, key.itemLevel, unresolvedTotal}, ",")
    return table.concat({header, table.concat(links, ":"), table.concat(types, ":"), table.concat(rows, ":")}, ";")
end

WowQuantCommodityQuotePacket = function(scan, books, name, realm, house, faction, bookKinds)
    if type(scan) ~= "table" or type(books) ~= "table"
        or not (safeLabel(name) and safeLabel(realm) and safeLabel(faction) and uint(house, 1))
        or scan.character ~= name or scan.house ~= house or scan.status ~= "finished"
        or not (uint(scan.startedAt, 1) and uint(scan.finishedAt, scan.startedAt))
        or type(scan.items) ~= "table" or type(scan.passed) ~= "table" or type(scan.failed) ~= "table"
        or #scan.items < 1 or #scan.items > PAGE_ITEMS or scan.requested ~= #scan.items
        or scan.complete ~= #scan.items or #scan.passed ~= #scan.items or #scan.failed ~= 0 then
        return nil
    end
    local seen, items, lines = {}, {}, {}
    local mixed = false
    for index, item in ipairs(scan.items) do
        if not uint(item, 1) or scan.passed[index] ~= item or seen[item] then return nil end
        seen[item] = true
        items[index] = tostring(item)
        local kind = bookKinds and bookKinds[item] or "commodity"
        local key = kind == "item" and "i:" .. item .. ":0" or "c:" .. item
        local book = books[key]
        if type(book) ~= "table" or book.item ~= item or book.kind ~= kind or book.market ~= "faction"
            or book.character ~= name or book.house ~= house or book.faction ~= faction
            or (book.realm ~= "" and book.realm ~= realm) or book.complete ~= true or book.ownershipSafe ~= true
            or not uint(book.ts, scan.startedAt) or book.ts > scan.finishedAt
            or type(book.tiers) ~= "table" or book.resultCount ~= #book.tiers or #book.tiers > 2000 then
            return nil
        end
        local offset, hasRealm = book.ts - scan.startedAt, book.realm == "" and 0 or 1
        if kind == "item" then
            local line = encodeItemBook(book, item, offset, hasRealm)
            if not line then return nil end
            lines[#lines + 1] = line
            mixed = true
        else
            local rows = {table.concat({item, offset, #book.tiers, hasRealm}, ",")}
            for _, tier in ipairs(book.tiers) do
                local flags = ownershipFlags(tier)
                if not flags then return nil end
                rows[#rows + 1] = table.concat({tier.price, tier.qty, tier.own, flags}, ",")
            end
            lines[#lines + 1] = table.concat(rows, ";")
        end
    end
    local format = mixed and "market_scan_v2" or "commodity_scan_v1"
    table.insert(lines, 1, table.concat({"WQ1", name, realm, house, format, scan.finishedAt,
                                        scan.startedAt, faction, table.concat(items, ",")}, "|"))
    local packet = table.concat(lines, "\n")
    if #packet <= MAX_PACKET_BYTES then return packet end
end
