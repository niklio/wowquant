-- Personal bank only. This observer never moves an item or requests a bank interaction.
local function integer(value, minimum)
    if issecretvalue and issecretvalue(value) then return nil end
    if type(value) == "number" and value >= minimum and value < 10^15 and value == math.floor(value) then return value end
end

local function safeLabel(value)
    return type(value) == "string" and value ~= "" and not value:find("[|\n]")
end

function WowQuantPersonalBankCheckpoint(name, realm, house, stamp)
    local container = C_Container
    if not (safeLabel(name) and safeLabel(realm) and integer(house,1) and integer(stamp,1)
            and container and container.GetContainerNumSlots and container.GetContainerItemInfo) then return end
    local index = Enum and Enum.BagIndex
    local main = index and index.Bank or BANK_CONTAINER or -1
    local ids = {main}
    local first = (NUM_TOTAL_EQUIPPED_BAG_SLOTS or NUM_BAG_SLOTS or 4) + 1
    for bag=first,first+(NUM_BANKBAGSLOTS or 7)-1 do ids[#ids+1] = bag end
    if index and index.Reagentbank then ids[#ids+1] = index.Reagentbank end

    local counts, blocked, seen = {}, {}, {}
    local slotTotal = 0
    for _, bag in ipairs(ids) do
        if not seen[bag] then
            seen[bag] = true
            local slots = integer(container.GetContainerNumSlots(bag),0)
            if not slots or slots > 500 or (bag==main and slots==0) then return end
            slotTotal = slotTotal + slots
            local occupied = 0
            for slot=1,slots do
                local item = container.GetContainerItemInfo(bag,slot)
                if item then
                    local itemID, quantity = integer(item.itemID,1), integer(item.stackCount,1)
                    if not itemID or not quantity then return end
                    counts[itemID] = (counts[itemID] or 0) + quantity
                    -- Unknown binding is treated as unavailable to sell.
                    local bound = item.isBound
                    if (issecretvalue and issecretvalue(bound)) or bound ~= false then blocked[itemID] = true end
                    occupied = occupied + 1
                elseif container.GetContainerItemID and container.GetContainerItemID(bag,slot) then
                    return
                end
            end
            if slots > 0 and container.GetContainerNumFreeSlots then
                local free = integer(container.GetContainerNumFreeSlots(bag),0)
                if free and slots - occupied ~= free then return end
            end
        end
    end
    local items, rows = {}, {}
    for item in pairs(counts) do items[#items+1] = item end
    table.sort(items)
    for _, item in ipairs(items) do
        rows[#rows+1] = table.concat({item,counts[item],blocked[item] and 1 or 0},",")
    end
    local identity = table.concat({"WQ1",name,realm,house,"bank_checkpoint_v1",stamp,slotTotal},"|")
    local packet = identity .. "\n" .. table.concat(rows,";")
    if #packet <= 12000 then return packet end
end
