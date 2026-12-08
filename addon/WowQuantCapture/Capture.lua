-- Passive observation, with optional player-requested depth searches.
-- SavedVariables reach disk on /reload or logout, not at every search event.
local AH = C_AuctionHouse
local frame = CreateFrame("Frame")
local ready, open, market = false, false, "unknown"
local liveOwned, liveInbox, liveQuoteScan, liveMailCheckpoint = {}, nil, nil, nil
local liveMoney, liveCreated = {}, {}
local LIVE_POSTING_EVENTS = 16
local inboxOpen = false
local personalBankOpenedAt
local merchantOpen = false
local purchaseCandidates = {}
local MAX_BOOKS, MAX_ROWS = 120, 2000
local MAX_RESEARCH_ITEMS, MAX_RESEARCH_BOOKS = 12, 24
local MAX_AUCTION_EVENTS, MAX_MAIL_KEYS, MAX_CANCEL_SIGNALS = 2000, 500, 500
local depthScan
local researchItems = {}

local function number(x)
    if issecretvalue and issecretvalue(x) then return nil end
    if type(x) == "number" then return x end
end

local function rememberLive(rows,row)
    rows[#rows+1]=row
    if #rows>LIVE_POSTING_EVENTS then table.remove(rows,1) end
end

local function db()
    WowQuantDB = type(WowQuantDB) == "table" and WowQuantDB or {}
    WowQuantDB.version = 2
    WowQuantDB.books = WowQuantDB.books or {}
    WowQuantDB.depthScanVersion = 1
    WowQuantDB.wallets = WowQuantDB.wallets or {}
    WowQuantDB.mailboxes = WowQuantDB.mailboxes or {}
    WowQuantDB.bagCapacity = WowQuantDB.bagCapacity or {}
    WowQuantDB.auctionEvents = WowQuantDB.auctionEvents or {}
    WowQuantDB.ownedAuctions = WowQuantDB.ownedAuctions or {}
    WowQuantDB.auctionSeq = WowQuantDB.auctionSeq or 0
    WowQuantDB.telemetryEpoch = WowQuantDB.telemetryEpoch or time()
    WowQuantDB.telemetryMailSeen = WowQuantDB.telemetryMailSeen or {}
    WowQuantDB.telemetryMailOrder = WowQuantDB.telemetryMailOrder or {}
    WowQuantDB.cancelSignals = WowQuantDB.cancelSignals or {}
    WowQuantDB.cancelSignalOrder = WowQuantDB.cancelSignalOrder or {}
    return WowQuantDB
end

local function identity()
    local name = UnitName("player")
    local realm = GetNormalizedRealmName() or GetRealmName() or "?"
    if realm == "" then realm = "?" end
    local faction = UnitFactionGroup("player")
    local feed = ForeverProfiteerServerData
    local house = feed and feed.realms and feed.realms[realm.."-"..faction]
    return name, realm, house
end

local function text(x)
    if issecretvalue and issecretvalue(x) then return nil end
    if type(x) == "string" then return x end
end

local pendingCancel, cancelConfirmations = nil, {}

local function observeCancelAttempt(value)
    local id = number(value)
    if not ready or not open or market ~= "faction" or not id or id <= 0 then return end
    local at = time()
    if pendingCancel and at - pendingCancel.at <= 12 then
        pendingCancel = {at=at, ambiguous=true}
    else
        pendingCancel = {at=at, auctionID=id}
    end
end

local function recordCancelConfirmation(id, source)
    local at = time()
    local attempt = pendingCancel
    if not attempt or attempt.ambiguous or at - attempt.at > 12
        or (id and id ~= attempt.auctionID) then return end
    cancelConfirmations[#cancelConfirmations + 1] = {
        auctionID=attempt.auctionID, attemptedAt=attempt.at, at=at, source=source,
    }
    while #cancelConfirmations > 12 do table.remove(cancelConfirmations, 1) end
    pendingCancel = nil
end

if hooksecurefunc and AH and type(AH.CancelAuction) == "function" then
    hooksecurefunc(AH, "CancelAuction", observeCancelAttempt)
end

local function itemFromLink(link)
    link = text(link)
    if not link then return nil end
    return number(tonumber(link:match("item:(%d+)")))
end

-- Append-only, bounded passive evidence.  These observations never post,
-- cancel, search or buy.  They are written to disk only on /reload/logout and
-- remain research diagnostics until the external model has enough matched
-- personal lifecycles to validate sequential recycling.
local function auctionEvent(kind, fields)
    local d = db()
    local name, realm, house = identity()
    d.auctionSeq = d.auctionSeq + 1
    local event = {
        epoch=d.telemetryEpoch, seq=d.auctionSeq, at=time(), kind=kind,
        character=name, realm=realm, house=house, market=market,
        faction=UnitFactionGroup("player"),
    }
    for k,v in pairs(fields or {}) do
        if v ~= nil and event[k] == nil then event[k] = v end
    end
    local events = d.auctionEvents
    events[#events+1] = event
    while #events > MAX_AUCTION_EVENTS do table.remove(events,1) end
    d.at = time()
    return event
end

local function rememberMail(base, hour, occurrence)
    local d = db()
    -- Expiry can cross an hour boundary between inbox refreshes. Treat the
    -- same occurrence in adjacent inferred expiry hours as one message, while
    -- preserving multiple otherwise-identical sale mails in a single inbox.
    for offset=-1,1 do
        local candidate=base.."|"..tostring(hour+offset).."|"..tostring(occurrence)
        if d.telemetryMailSeen[candidate] then return false end
    end
    local key=base.."|"..tostring(hour).."|"..tostring(occurrence)
    d.telemetryMailSeen[key] = time()
    d.telemetryMailOrder[#d.telemetryMailOrder+1] = key
    while #d.telemetryMailOrder > MAX_MAIL_KEYS do
        local old = table.remove(d.telemetryMailOrder,1)
        d.telemetryMailSeen[old] = nil
    end
    return true
end

local function rememberCancel(auctionID)
    if not auctionID then return end
    local d,stamp=db(),time()
    d.cancelSignals[auctionID]=stamp
    d.cancelSignalOrder[#d.cancelSignalOrder+1]={auctionID,stamp}
    while #d.cancelSignalOrder > MAX_CANCEL_SIGNALS do
        local old=table.remove(d.cancelSignalOrder,1)
        if d.cancelSignals[old[1]]==old[2] then d.cancelSignals[old[1]]=nil end
    end
end

local function ownedRow(raw)
    if type(raw) ~= "table" or type(raw.itemKey) ~= "table" then return nil end
    local itemID = number(raw.itemKey.itemID)
    local auctionID = number(raw.auctionID)
    local quantity = number(raw.quantity) or 1
    if not itemID or not auctionID or quantity < 1 then return nil end
    local status = number(raw.status) or 0
    local buyout = number(raw.buyoutAmount)
    local stack = C_Item and C_Item.GetItemMaxStackSizeByID and number(C_Item.GetItemMaxStackSizeByID(itemID))
    local unitPrice, total
    if buyout then
        if stack and stack > 1 and status ~= 1 then
            unitPrice, total = buyout, buyout * quantity
        else
            total, unitPrice = buyout, math.floor(buyout / quantity)
        end
    end
    local timeLeft = number(raw.timeLeftSeconds)
    return {
        auctionID=auctionID, item=itemID, quantity=quantity, status=status,
        unitPrice=unitPrice, total=total, rawBuyout=buyout,
        timeLeft=timeLeft, endsAt=timeLeft and (time()+timeLeft) or nil,
    }
end

local function eventFields(row, extra)
    local out = {}
    for k,v in pairs(row or {}) do out[k] = v end
    for k,v in pairs(extra or {}) do out[k] = v end
    return out
end

local function captureOwned(reason)
    if not ready or not open or not AH or not AH.GetNumOwnedAuctions or not AH.GetOwnedAuctionInfo then return end
    local count = number(AH.GetNumOwnedAuctions())
    if not count then return end
    local rows, current = {}, {}
    for i=1,count do
        local row = ownedRow(AH.GetOwnedAuctionInfo(i))
        if row then
            rows[#rows+1] = row
            current[row.auctionID] = row
        end
    end
    local d = db()
    local name,realm,house = identity()
    local key = tostring(name).."-"..tostring(realm).."@"..tostring(house)..":"..tostring(market)
    local prior = d.ownedAuctions[key]
    local previous = {}
    if prior and type(prior.rows) == "table" then
        for _,row in ipairs(prior.rows) do
            if type(row) == "table" and number(row.auctionID) then previous[row.auctionID] = row end
        end
    end
    auctionEvent("owned_snapshot", {reason=reason,count=#rows,baseline=prior==nil and true or nil,
        auctions=prior==nil and rows or nil})
    if prior then
        for auctionID,row in pairs(current) do
            local old = previous[auctionID]
            if not old then
                auctionEvent("appeared",eventFields(row,{reason=reason}))
                if row.status == 1 then auctionEvent("sold_status",eventFields(row,{reason=reason})) end
            else
                if row.quantity < (old.quantity or row.quantity) then
                    auctionEvent("quantity_decrease",eventFields(row,{reason=reason,
                        beforeQuantity=old.quantity,afterQuantity=row.quantity,
                        units=(old.quantity or row.quantity)-row.quantity}))
                elseif row.quantity > (old.quantity or row.quantity) then
                    auctionEvent("quantity_increase",eventFields(row,{reason=reason,
                        beforeQuantity=old.quantity,afterQuantity=row.quantity,
                        units=row.quantity-(old.quantity or row.quantity)}))
                end
                if row.status ~= old.status then
                    auctionEvent(row.status==1 and "sold_status" or "status_change",
                        eventFields(row,{reason=reason,beforeStatus=old.status,afterStatus=row.status}))
                end
                if row.unitPrice and old.unitPrice and row.unitPrice ~= old.unitPrice then
                    auctionEvent("price_change",eventFields(row,{reason=reason,
                        beforeUnitPrice=old.unitPrice,afterUnitPrice=row.unitPrice}))
                end
            end
        end
        for auctionID,row in pairs(previous) do
            if not current[auctionID] then
                local cancelled = d.cancelSignals[auctionID]
                auctionEvent(cancelled and time()-cancelled<=120 and "disappeared_after_cancel" or "disappeared",
                    eventFields(row,{reason=reason}))
                d.cancelSignals[auctionID] = nil
            end
        end
    end
    d.ownedAuctions[key] = {at=time(),character=name,realm=realm,house=house,
        market=market,complete=true,rows=rows}
    if #rows == count then liveOwned[market] = d.ownedAuctions[key] end
end

local function wallet(allowZero, observedCash)
    if not ready then return end
    local money = observedCash or number(GetMoney())
    -- This client sometimes reports zero during a transition. Keep the last
    -- trusted observation unless PLAYER_MONEY confirms the zero.
    if not money or money < 0 or (money == 0 and not allowZero) then return end
    local name,realm,house = identity()
    local d,at=db(),time()
    local prior = d.wallets[name]
    local previousRevision = prior and prior.revision or 0
    d.moneyRevision = math.max(d.moneyRevision or 0, previousRevision)
    local changed = prior and prior.realm == realm and prior.house == house and prior.amount ~= money
    if allowZero or changed then d.moneyRevision = d.moneyRevision + 1 end
    if allowZero then
        rememberLive(liveMoney,{name=name,realm=realm,house=house,at=at,revision=d.moneyRevision,amount=money})
    end
    local sample = {amount=money,at=at,realm=realm,house=house,revision=d.moneyRevision}
    d.wallets[name] = sample
    return sample
end

local function auctionMailSubject(format, subject)
    if type(format) ~= "string" or type(subject) ~= "string" then return false end
    local pattern = "^" .. format:gsub("([%(%)%.%+%-%*%?%[%]%^%$])","%%%1"):gsub("%%s","(.+)") .. "$"
    return subject:match(pattern) ~= nil
end

local function mailbox()
    if not ready or not GetInboxNumItems or not GetInboxHeaderInfo then return end
    local loaded,total = GetInboxNumItems()
    loaded,total = number(loaded),number(total)
    local countsKnown = loaded ~= nil and total ~= nil
    loaded = loaded or 0
    local name,realm,house=identity()
    local money,ahMoney = 0,0
    local moneyComplete = true
    local attachments, buyerLetters, returnLetters = {}, {}, {}
    local allItems = inboxOpen and countsKnown and loaded == total and type(GetInboxItem) == "function"
    local occurrences = {}
    for i=1,loaded do
        local _,_,sender,subject,amount,_,daysLeft,hasItem = GetInboxHeaderInfo(i)
        local letterItems = {}
        if allItems then
            local countFound = 0
            for slot=1,(ATTACHMENTS_MAX_RECEIVE or 16) do
                local label,id,_,count = GetInboxItem(i,slot)
                if label or id then
                    id,count=number(id),number(count)
                    if not id or not count or count < 1 then allItems=false; break end
                    attachments[id]=(attachments[id] or 0)+count
                    letterItems[#letterItems+1]={slot=slot,item=id,quantity=count}
                    countFound=countFound+1
                end
            end
            if (hasItem == true and countFound == 0) or (number(hasItem) and countFound ~= hasItem) then
                allItems=false
            end
        end
        amount=number(amount)
        if amount == nil then moneyComplete=false end
        amount=amount or 0
        money=money+amount
        local kind,itemName,other,bid,buyout,deposit,consignment,_,_,_,count
        if GetInboxInvoiceInfo then
            kind,itemName,other,bid,buyout,deposit,consignment,_,_,_,count = GetInboxInvoiceInfo(i)
        end
        if kind=="seller" then ahMoney=ahMoney+amount end
        if kind=="buyer" and #letterItems>0 then
            buyerLetters[#buyerLetters+1]={index=i,attachments=letterItems}
        elseif #letterItems>0 and text(sender) and sender:find("Auction House",1,true)
            and (auctionMailSubject(AUCTION_REMOVED_MAIL_SUBJECT,text(subject))
                or auctionMailSubject(AUCTION_EXPIRED_MAIL_SUBJECT,text(subject))) then
            returnLetters[#returnLetters+1]={index=i,attachments=letterItems}
        end
        if kind=="seller" or kind=="buyer" then
            local expiryHour = number(daysLeft) and math.floor((time()+daysLeft*86400)/3600) or -1
            local link=GetInboxItemLink and GetInboxItemLink(i,1)
            local mailBase = table.concat({tostring(name),tostring(realm),tostring(house),
                tostring(subject),tostring(kind),tostring(itemName),
                tostring(buyout or bid or 0),tostring(count or 0)},"|")
            occurrences[mailBase]=(occurrences[mailBase] or 0)+1
            local ordinal=occurrences[mailBase]
            local mailKey=mailBase.."|"..tostring(expiryHour).."|"..tostring(ordinal)
            if rememberMail(mailBase,expiryHour,ordinal) then
                auctionEvent(kind=="seller" and "mail_settlement" or "buyer_mail_arrival",{
                    mailKey=mailKey,sender=text(sender),subject=text(subject),itemName=text(itemName),
                    item=itemFromLink(link),link=text(link),other=text(other),quantity=number(count),money=amount,
                    bid=number(bid),buyout=number(buyout),deposit=number(deposit),
                    consignment=number(consignment),daysLeft=number(daysLeft),
                })
            end
        end
    end
    local observedAt = time()
    local walletCash = number(GetMoney())
    wallet(false, walletCash)
    db().mailboxes[name]={money=money,ahMoney=ahMoney,at=observedAt,character=name,realm=realm,house=house,
        complete=total~=nil and loaded>=total,loaded=loaded,total=total,
        wallet_cash=walletCash,wallet_revision=db().moneyRevision or 0,
        buyerLetters=allItems and buyerLetters or nil,returnLetters=allItems and returnLetters or nil}
    if allItems then
        liveInbox={at=observedAt, items=attachments, money=money, ahMoney=ahMoney}
    end
    local mailPacket = allItems and moneyComplete and WowQuantMailboxCheckpoint
        and WowQuantMailboxCheckpoint(db().mailboxes[name], attachments)
    if mailPacket and (not liveMailCheckpoint or liveMailCheckpoint.text ~= mailPacket) then
        liveMailCheckpoint = {text=mailPacket, at=observedAt}
    elseif not mailPacket then
        liveMailCheckpoint = nil
    end
end

local mailRereadPending = false
local function scheduleMailboxReread()
    if not inboxOpen or mailRereadPending or not C_Timer or not C_Timer.After then return end
    mailRereadPending = true
    C_Timer.After(1.05,function()
        mailRereadPending = false
        if inboxOpen then
            local ok,err = pcall(mailbox)
            if not ok then db().lastError=tostring(err) end
        end
    end)
end

local function classifyMarket()
    -- These are the goblin AH zones used by Profiteer. Unknown map is rejected.
    local map = C_Map and C_Map.GetBestMapForUnit("player")
    if not map then return "unknown" end
    if map == 1434 or map == 1446 or map == 1452 then return "neutral" end
    -- Only known faction-capital auction houses are accepted in v1.
    if map == 1453 or map == 1455 or map == 1457 or map == 1454 or map == 1456 or map == 1458 then
        return "faction"
    end
    return "unknown"
end

local function store(key, book)
    if not ready or not open then return end
    local d = db()
    book.ts = time()
    book.market = market
    book.faction = UnitFactionGroup("player")
    book.realm = GetNormalizedRealmName() or GetRealmName() or "?"
    local realmKey = book.realm ~= "" and book.realm or "?"
    local feed = ForeverProfiteerServerData
    if feed and feed.realms then book.house = feed.realms[realmKey.."-"..book.faction] end
    book.character = UnitName("player")
    d.books[key] = book
    if market == "faction" and book.house and book.kind == "commodity" and book.complete
        and researchItems[book.item] and #book.tiers > 0 then
        local journal = type(d.depthResearchBooks) == "table" and d.depthResearchBooks or {}
        d.depthResearchBooks = journal
        local previous = journal[#journal]
        if previous and previous.item == book.item and previous.ts == book.ts then
            journal[#journal] = book
        else
            journal[#journal+1] = book
            if #journal > MAX_RESEARCH_BOOKS then table.remove(journal, 1) end
        end
    end
    d.at, d.money = time(), GetMoney()
    local count, oldest, oldestAt = 0, nil, math.huge
    for k,v in pairs(d.books) do
        count = count + 1
        if (v.ts or 0) < oldestAt then oldest, oldestAt = k, v.ts or 0 end
    end
    if count > MAX_BOOKS and oldest then d.books[oldest] = nil end
    return book
end

local function commodity(itemID)
    if not number(itemID) or not AH then return end
    local count = number(AH.GetNumCommoditySearchResults(itemID))
    if not count then return end
    local tiers = {}
    local ownershipSafe = true
    for i=1,math.min(count,MAX_ROWS) do
        local r = AH.GetCommoditySearchResultInfo(itemID,i)
        local price, qty = r and number(r.unitPrice), r and number(r.quantity)
        if price and qty then
            -- A same-account listing is just as unbuyable as this character's
            -- own listing.  Keep an explicit provenance flag and also map the
            -- entire result to `own` so every existing live-book consumer
            -- fails closed without needing to understand the newer field.
            local flagsKnown = type(r.containsOwnerItem) == "boolean"
                and type(r.containsAccountItem) == "boolean"
            local ownerItems = number(r.numOwnerItems)
            local unbuyable = not flagsKnown or r.containsOwnerItem == true
                or r.containsAccountItem == true
                or (ownerItems ~= nil and ownerItems > 0)
            ownershipSafe = ownershipSafe and flagsKnown
            tiers[#tiers+1] = {
                price=price,qty=qty,own=unbuyable and qty or 0,
                unbuyable=unbuyable,ownershipSafe=flagsKnown,
                containsOwnerItem=r.containsOwnerItem == true,
                containsAccountItem=r.containsAccountItem == true,
            }
        end
    end
    local complete = false
    if AH.HasFullCommoditySearchResults then complete = AH.HasFullCommoditySearchResults(itemID) == true end
    return store("c:"..itemID,{item=itemID,kind="commodity",tiers=tiers,resultCount=count,
        ownershipSafe=ownershipSafe,
        complete=complete and count<=MAX_ROWS and ownershipSafe})
end

local function item(key)
    if type(key) ~= "table" or not number(key.itemID) or not AH then return end
    local count = number(AH.GetNumItemSearchResults(key))
    if not count then return end
    local tiers = {}
    local stack = C_Item and C_Item.GetItemMaxStackSizeByID and C_Item.GetItemMaxStackSizeByID(key.itemID)
    local ownershipSafe = true
    local unresolvedGroupedItemQuantity = 0
    for i=1,math.min(count,MAX_ROWS) do
        local r = AH.GetItemSearchResultInfo(key,i)
        local price, qty = r and number(r.buyoutAmount), r and number(r.quantity)
        -- Forever reports buyout per item; grouped identical single items retain available count.
        if price and price>0 and qty then
            local auctionID=number(r.auctionID)
            local flagsKnown = type(r.containsOwnerItem) == "boolean"
                and type(r.containsAccountItem) == "boolean"
            local unbuyable = not flagsKnown or r.containsOwnerItem == true
                or r.containsAccountItem == true
            local capturedQty, unresolvedQty = qty, 0
            -- For max-stack-one items the API can group several auctions in a
            -- single result while exposing only one auction ID.  Preserve the
            -- one identified auction and require another scan for the rest.
            if number(stack) == 1 and qty > 1 then
                capturedQty, unresolvedQty = 1, qty - 1
                unresolvedGroupedItemQuantity = unresolvedGroupedItemQuantity + unresolvedQty
            end
            ownershipSafe = ownershipSafe and flagsKnown
            tiers[#tiers+1] = {
                price=price,qty=capturedQty,own=unbuyable and capturedQty or 0,
                unbuyable=unbuyable,ownershipSafe=flagsKnown,
                containsOwnerItem=r.containsOwnerItem == true,
                containsAccountItem=r.containsAccountItem == true,
                auctionID=auctionID,auctionCount=auctionID and 1 or 0,
                indivisible=true,stack=number(stack),link=r.itemLink,
                groupedResult=unresolvedQty > 0,
                unresolvedQuantity=unresolvedQty,
            }
            if auctionID and flagsKnown and not unbuyable then
                purchaseCandidates[auctionID]={item=key.itemID,quantity=capturedQty,
                    unitPrice=price,link=text(r.itemLink)}
            end
        end
    end
    local variant = (number(key.itemSuffix) or 0) ~= 0 or (number(key.battlePetSpeciesID) or 0) ~= 0
    local complete = AH.HasFullItemSearchResults and AH.HasFullItemSearchResults(key) == true
    return store("i:"..key.itemID..":"..(key.itemSuffix or 0),{item=key.itemID,kind="item",variant=variant,resultCount=count,
        tiers=tiers,ownershipSafe=ownershipSafe,
        unresolvedGroupedItemQuantity=unresolvedGroupedItemQuantity,
        complete=complete and count<=MAX_ROWS and ownershipSafe,itemKey=key})
end

-- One explicit slash command refreshes the exact market books on a watchlist.
-- Use the same completeness and ownership checks as ordinary searches.
local function endDepthScan(status)
    local run = depthScan
    if not run then return end
    depthScan = nil
    if run.ticker then run.ticker:Cancel() end
    run.result.status = status
    run.result.finishedAt = time()
    local name, realm, house = identity()
    local packet = WowQuantCommodityQuotePacket and WowQuantCommodityQuotePacket(
        run.result, db().books, name, realm, house, UnitFactionGroup("player"), run.bookKinds)
    liveQuoteScan = packet and {text=packet, at=run.result.finishedAt} or nil
    local after = run.result.complete .. "/" .. #run.ids .. " complete."
    if liveQuoteScan then
        after = after .. " Sending captured books to the live feed."
    else
        after = after .. " A complete live quote was unavailable."
    end
    if #run.result.failed > 0 then
        after = after .. " Incomplete items: " .. table.concat(run.result.failed, ", ") .. "."
    end
    print("WoW Quant depth scan " .. status .. ". " .. after)
end

local function finishDepthItem(run, success, kind)
    local result = run.result
    if success then
        result.complete = result.complete + 1
        result.passed[#result.passed+1] = run.current.id
        run.bookKinds[run.current.id] = kind
    else
        result.failed[#result.failed+1] = run.current.id
    end
    run.current = nil
    if run.index == #run.ids then endDepthScan("finished") end
end

local function depthResult(kind, arg, book)
    local run = depthScan
    local current = run and run.current
    if not current or current.phase ~= "waiting" then return end
    local key = current.key
    if kind == "commodity" then
        if arg ~= current.id then return end
    else
        if type(arg) ~= "table" or arg.itemID ~= key.itemID
            or (arg.itemLevel or 0) ~= (key.itemLevel or 0)
            or (arg.itemSuffix or 0) ~= (key.itemSuffix or 0)
            or (arg.battlePetSpeciesID or 0) ~= (key.battlePetSpeciesID or 0) then return end
    end
    if book and book.complete then
        finishDepthItem(run, not book.variant, kind)
        return
    end
    local full, count, requestMore, target
    if kind == "commodity" then
        full = AH.HasFullCommoditySearchResults and AH.HasFullCommoditySearchResults(arg)
        count = number(AH.GetNumCommoditySearchResults(arg))
        requestMore, target = AH.RequestMoreCommoditySearchResults, arg
    else
        full = AH.HasFullItemSearchResults and AH.HasFullItemSearchResults(arg)
        count = number(AH.GetNumItemSearchResults(arg))
        requestMore, target = AH.RequestMoreItemSearchResults, arg
    end
    if full or (count and count >= MAX_ROWS) then
        finishDepthItem(run, false)
    elseif type(requestMore) == "function" and count and count > current.pagedCount then
        current.phase = "more"
        current.requestMore, current.target, current.pagedCount = requestMore, target, count
    end
end

local function pumpDepthScan(run)
    if depthScan ~= run then return end
    if not open or market ~= "faction" then
        endDepthScan("stopped")
        return
    end
    local current = run.current
    if not current then
        run.index = run.index + 1
        local id = run.ids[run.index]
        current = {id=id, key=AH.MakeItemKey(id), deadline=time()+20, phase="search", pagedCount=-1}
        run.current = current
    end
    if time() >= current.deadline then
        if AH.IsThrottledMessageSystemReady and not AH.IsThrottledMessageSystemReady() then
            endDepthScan("stopped while the Auction House was throttled")
            return
        end
        finishDepthItem(run, false)
        return
    end
    if not current.key then
        finishDepthItem(run, false)
        return
    end
    if current.phase == "waiting" then return end
    if AH.IsThrottledMessageSystemReady and not AH.IsThrottledMessageSystemReady() then return end
    if current.phase == "search" then
        if AH.GetItemKeyInfo and not AH.GetItemKeyInfo(current.key) then
            if not current.requestedInfo and C_Item and C_Item.RequestLoadItemDataByID then
                current.requestedInfo = true
                C_Item.RequestLoadItemDataByID(current.id)
            end
            return
        end
        current.phase = "waiting"
        local sortOrder = Enum and Enum.AuctionHouseSortOrder and Enum.AuctionHouseSortOrder.Price
        local sorts = sortOrder and {{sortOrder=sortOrder,reverseSort=false}} or {}
        if not pcall(AH.SendSearchQuery,current.key,sorts,true) then finishDepthItem(run, false) end
    else
        current.phase = "waiting"
        if not pcall(current.requestMore,current.target) then finishDepthItem(run, false) end
    end
end

local function requestedItems(input)
    local ids, seen = {}, {}
    for word in input:gmatch("%S+") do
        local id = word:match("^%d+$") and tonumber(word)
        if not id or id < 1 or id > 2147483647 then return end
        if not seen[id] then
            seen[id] = true
            ids[#ids+1] = id
        end
    end
    return ids, seen
end

SLASH_WOWQUANTRESEARCH1 = "/wqresearch"
SlashCmdList["WOWQUANTRESEARCH"] = function(input)
    input = input or ""
    if input:match("^%s*stop%s*$") then
        researchItems = {}
        print("WoW Quant stopped retaining extra copies of observed research books.")
        return
    end
    local ids, items = requestedItems(input)
    if not ids or #ids == 0 or #ids > MAX_RESEARCH_ITEMS then
        print("Use /wqresearch with 1 to " .. MAX_RESEARCH_ITEMS .. " item IDs.")
        return
    end
    researchItems = items
    print("WoW Quant will retain books from normal searches for " .. #ids .. " items until the next reload.")
end

SLASH_WOWQUANTDEPTH1 = "/wqscan"
SlashCmdList["WOWQUANTDEPTH"] = function(input)
    input = input or ""
    if input:match("^%s*stop%s*$") then endDepthScan("stopped"); return end
    if depthScan then print("WoW Quant depth scan is already running."); return end
    local character, _, house = identity()
    if not ready or not open or market ~= "faction" or not house then
        print("Open the mapped faction Auction House before scanning.")
        return
    end
    if not (AH and AH.SendSearchQuery and AH.MakeItemKey and C_Timer and C_Timer.NewTicker) then
        print("This client does not expose the market depth scan API.")
        return
    end
    local ids = requestedItems(input)
    if not ids then
        print("Use /wqscan followed by item IDs separated by spaces.")
        return
    end
    if #ids == 0 or #ids > MAX_BOOKS then
        print("Use /wqscan with 1 to " .. MAX_BOOKS .. " item IDs.")
        return
    end
    local result = {status="running",startedAt=time(),requested=#ids,complete=0,passed={},failed={},
                    items=ids,character=character,house=house}
    db().depthScan = result
    local run = {ids=ids,index=0,result=result,bookKinds={}}
    depthScan = run
    run.ticker = C_Timer.NewTicker(0.25,function() pumpDepthScan(run) end)
    print("WoW Quant depth scan started for " .. #ids .. " items.")
    pumpDepthScan(run)
end

frame:SetScript("OnEvent", function(_, event, arg, message)
    if event == "ADDON_LOADED" and arg == "WowQuantCapture" then
        db(); ready = true
    elseif event == "PLAYER_LOGIN" and ready then
        if C_Timer and C_Timer.After then C_Timer.After(2,function() wallet(false) end) end
    elseif event == "AUCTION_HOUSE_SHOW" then
        open, market = true, classifyMarket()
    elseif event == "AUCTION_HOUSE_CLOSED" then
        open = false
        pendingCancel, cancelConfirmations = nil, {}
        endDepthScan("stopped")
    elseif event == "AUCTION_HOUSE_BROWSE_RESULTS_UPDATED" and depthScan then
        endDepthScan("stopped because a browse scan started")
    elseif event == "OWNED_AUCTIONS_UPDATED" and ready and open then
        local ok,err=pcall(captureOwned,"owned_update")
        if not ok then db().lastError=tostring(err) end
    elseif event == "AUCTION_HOUSE_AUCTION_CREATED" and ready and open then
        local id=number(arg)
        auctionEvent("created_signal",{auctionID=id})
        if id and market=="faction" then
            local name,realm,house=identity()
            rememberLive(liveCreated,{name=name,realm=realm,house=house,at=time(),auctionID=id})
        end
    elseif event == "AUCTION_HOUSE_PURCHASE_COMPLETED" and ready and open then
        local auctionID=number(arg)
        local candidate=auctionID and purchaseCandidates[auctionID]
        auctionEvent("purchase_succeeded",{
            auctionID=auctionID,item=candidate and candidate.item,
            quantity=candidate and candidate.quantity,
            unitPrice=candidate and candidate.unitPrice,
            link=candidate and candidate.link,
            identified=auctionID~=nil and candidate~=nil,
        })
        if auctionID then purchaseCandidates[auctionID]=nil end
    elseif event == "COMMODITY_PURCHASE_SUCCEEDED" and ready and open then
        -- The Forever client exposes no identifying arguments for this event.
        -- Preserve its timestamp without guessing an item or quantity.
        auctionEvent("commodity_purchase_succeeded",{identified=false})
    elseif event == "AUCTION_CANCELED" and ready and open then
        local auctionID=number(arg)
        rememberCancel(auctionID)
        auctionEvent("cancelled_signal",{auctionID=auctionID})
        if auctionID and auctionID > 0 then recordCancelConfirmation(auctionID,"native_id") end
    elseif event == "UI_INFO_MESSAGE" and ready and open and market == "faction" then
        local message = text(message)
        if message and ERR_AUCTION_REMOVED and message == ERR_AUCTION_REMOVED then
            recordCancelConfirmation(nil,"native_success_message")
        end
    elseif event == "COMMODITY_SEARCH_RESULTS_UPDATED" and ready and open then
        local ok, book = pcall(commodity,arg)
        if ok then depthResult("commodity",arg,book) else db().lastError = tostring(book) end
    elseif event == "ITEM_SEARCH_RESULTS_UPDATED" and ready and open then
        local ok, book = pcall(item,arg)
        if ok then depthResult("item",arg,book) else db().lastError = tostring(book) end
    elseif event == "BANKFRAME_OPENED"
        or (event == "PLAYER_INTERACTION_MANAGER_FRAME_SHOW" and Enum and Enum.PlayerInteractionType
            and arg == Enum.PlayerInteractionType.Banker) then
        personalBankOpenedAt = personalBankOpenedAt or time()
    elseif event == "BANKFRAME_CLOSED"
        or (event == "PLAYER_INTERACTION_MANAGER_FRAME_HIDE" and Enum and Enum.PlayerInteractionType
            and arg == Enum.PlayerInteractionType.Banker) then
        personalBankOpenedAt = nil
    elseif event == "MERCHANT_SHOW" then
        merchantOpen = true
    elseif event == "MERCHANT_CLOSED" then
        merchantOpen = false
    elseif event == "MAIL_SHOW" then
        inboxOpen=true
    elseif event == "MAIL_CLOSED" then
        inboxOpen=false
    elseif event == "MAIL_INBOX_UPDATE" and ready then
        local ok,err=pcall(mailbox)
        if not ok then db().lastError=tostring(err) end
        scheduleMailboxReread()
    elseif (event == "PLAYER_LOGOUT" or event == "PLAYER_MONEY") and ready then
        wallet(event=="PLAYER_MONEY")
        if event=="PLAYER_MONEY" then scheduleMailboxReread() end
        db().at, db().money = time(), GetMoney()
    end
end)
for _,event in ipairs({"ADDON_LOADED","AUCTION_HOUSE_SHOW","AUCTION_HOUSE_CLOSED","AUCTION_HOUSE_BROWSE_RESULTS_UPDATED",
    "COMMODITY_SEARCH_RESULTS_UPDATED","ITEM_SEARCH_RESULTS_UPDATED","OWNED_AUCTIONS_UPDATED",
    "AUCTION_HOUSE_PURCHASE_COMPLETED","COMMODITY_PURCHASE_SUCCEEDED",
    "AUCTION_HOUSE_AUCTION_CREATED","AUCTION_CANCELED","UI_INFO_MESSAGE","PLAYER_LOGOUT","PLAYER_MONEY",
    "PLAYER_LOGIN","MAIL_SHOW","MAIL_CLOSED","MAIL_INBOX_UPDATE","BANKFRAME_OPENED","BANKFRAME_CLOSED",
    "PLAYER_INTERACTION_MANAGER_FRAME_SHOW","PLAYER_INTERACTION_MANAGER_FRAME_HIDE","MERCHANT_SHOW","MERCHANT_CLOSED"}) do
    frame:RegisterEvent(event)
end

-- The dashboard reads these cells from the existing lossless capture. Each
-- component has its own page cursor, game observation time and whole-message
-- checksum so a dropped frame or a large auction list cannot corrupt the bags.
if C_Timer and C_Timer.NewTicker then
    local display, ticker
    local cols, rows, size, pageBytes = 16, 3, 4, 123
    local markers = {[1]=0xEA31A6,[16]=0x22CB73,[33]=0x7841ED}
    local fields, packets = {}, {}
    local liveBagCheckpoint
    local kinds = {"bags","bags_checkpoint_v1","mail","faction","neutral","wallet"}
    local turn, priorityTick = 0, 0
    local quotePacket, quoteSource, mailPacket, mailSource
    local ledgerPacket, ledgerDirty, ledgerSubscribed, ledgerAt, ledgerStartupUntil
    local LEDGER_WIRE_SECONDS = 45
    local auctionsPacket, auctionsSubscribed, auctionsDirty
    local auctionsAt = {}
    local bankPacket, bankReadAt
    local journalPacket, journalSeq, journalAt, journalRefresh
    local journalReplayPacket
    local REPLAY_PACKET_SECONDS, REPLAY_PRIORITY_SLOT = 120, 7
    local checkpointRequestedAt
    local walletTurn, lastPriorityChange, lastPriorityAuction

    local function countsText(counts)
        local ids, parts = {}, {}
        for id in pairs(counts) do ids[#ids+1]=id end
        table.sort(ids)
        for _,id in ipairs(ids) do parts[#parts+1]=id..","..counts[id] end
        return table.concat(parts,";")
    end

    local function pockets(name,realm,house,at)
        local c=C_Container
        if not c or not c.GetContainerItemInfo or not c.GetContainerNumSlots then return end
        local cash=number(GetMoney())
        if not cash or cash<0 or (number(c.GetContainerNumSlots(0)) or 0)<1 then return end
        local counts={}
        local freeFn=c.GetContainerNumFreeSlots
        local ordinaryFree,ordinaryTotal,capacityKnown=0,0,type(freeFn)=="function"
        for bag=0,(NUM_TOTAL_EQUIPPED_BAG_SLOTS or NUM_BAG_SLOTS or 4) do
            local slots=number(c.GetContainerNumSlots(bag))
            if not slots or slots<0 then return end
            local occupied=0
            for slot=1,slots do
                local info=c.GetContainerItemInfo(bag,slot)
                if info then
                    local id,qty=number(info.itemID),number(info.stackCount)
                    if not id or id<1 or not qty or qty<1 then return end
                    counts[id]=(counts[id] or 0)+qty
                    occupied=occupied+1
                elseif c.GetContainerItemID and c.GetContainerItemID(bag,slot) then
                    return
                end
            end
            if capacityKnown and slots>0 then
                local free,bagType=freeFn(bag)
                free,bagType=number(free),number(bagType)
                if bag==0 and bagType==nil then bagType=0 end
                if bagType==0 then
                    local empty=slots-occupied
                    if free==nil or free<0 or free>slots then
                        capacityKnown=false
                    else
                        ordinaryFree=ordinaryFree+math.min(empty,free)
                        ordinaryTotal=ordinaryTotal+slots
                    end
                elseif bagType==nil then
                    capacityKnown=false
                end
            end
        end
        if ready and capacityKnown and ordinaryTotal>0 and name and realm and number(house) then
            db().bagCapacity[name.."-"..realm]={
                at=at,character=name,realm=realm,house=house,
                ordinaryFreeSlots=ordinaryFree,ordinaryTotalSlots=ordinaryTotal,
                counts=counts,complete=true,
            }
        elseif ready and name and realm then
            db().bagCapacity[name.."-"..realm]=nil
        end
        local countText = countsText(counts)
        local observedWallet = wallet(false, cash)
        local wallets = ready and db().wallets
        local savedWallet = observedWallet or (wallets and wallets[name])
        if (savedWallet and savedWallet.amount == cash and savedWallet.realm == realm and savedWallet.house == house
            and savedWallet.at and savedWallet.revision and savedWallet.at <= at) then
            local capacity = capacityKnown and ordinaryTotal > 0
            local body = table.concat({cash,savedWallet.revision,savedWallet.at,
                capacity and ordinaryFree or 0,capacity and ordinaryTotal or 0},",") .. "\n" .. countText
            liveBagCheckpoint = {at=at,body=body}
        else
            liveBagCheckpoint = nil
        end
        return cash.."|"..countText
    end

    local function framePacket(text, body, at, observation)
        local a,b=1,0
        for i=1,#text do
            a=(a+text:byte(i))%65521
            b=(b+a)%65521
        end
        return {text=text,body=body,at=at,a=a,b=b,page=0,observation=observation}
    end

    local function packet(kind, prior)
        local name,realm,house=identity()
        if not name or not realm or not number(house) then return end
        local at,body
        if kind=="bags" then
            at=time()
            if prior and at-prior.at<2 then return prior end
            liveBagCheckpoint = nil
            body=pockets(name,realm,house,at)
        elseif kind=="bags_checkpoint_v1" then
            local observed = liveBagCheckpoint
            if not observed then return end
            if prior and prior.observation == observed then return prior end
            at,body=observed.at,observed.body
            local text=table.concat({"WQ1",name,realm,house,kind,at,body},"|")
            if #text<=12000 then return framePacket(text,body,at,observed) end
            return
        elseif kind=="wallet" then
            local last=liveMoney[#liveMoney]
            if not last or last.name~=name or last.realm~=realm or last.house~=house then return end
            at=last.at
            local money,created={},{}
            for _,r in ipairs(liveMoney) do
                if r.name==name and r.realm==realm and r.house==house then
                    money[#money+1]=table.concat({r.revision,r.at,r.amount},",")
                end
            end
            for _,r in ipairs(liveCreated) do
                if r.name==name and r.realm==realm and r.house==house then
                    created[#created+1]=r.auctionID..","..r.at
                end
            end
            body=table.concat(money,";").."|"..table.concat(created,";")
            if prior and prior.body==body then return prior end
        elseif kind=="mail" then
            if not liveInbox then return end
            at=liveInbox.at
            if prior and prior.observation==liveInbox then return prior end
            body=liveInbox.money.."|"..liveInbox.ahMoney.."|"..countsText(liveInbox.items)
        else
            local observed=liveOwned[kind]
            if not observed or observed.character~=name or observed.realm~=realm or observed.house~=house then return end
            at=observed.at
            if prior and prior.observation==observed then return prior end
            local entries={}
            for _,r in ipairs(observed.rows) do
                entries[#entries+1]=table.concat({r.item,r.quantity,r.status,r.unitPrice or "-",
                    r.total or "-",r.endsAt or "-",r.auctionID},",")
            end
            body=table.concat(entries,";")
        end
        if not body then return end
        local text=table.concat({"WQ1",name,realm,house,kind,at,body},"|")
        if #text>131072 then return end
        return framePacket(text, body, at, kind=="mail" and liveInbox or liveOwned[kind])
    end

    local function paint(cell,word)
        cell:SetColorTexture(math.floor(word/65536)/255,math.floor(word/256)%256/255,word%256/255,1)
    end

    local function emit(p)
        paint(fields[1],#p.text); paint(fields[2],p.page)
        paint(fields[3],p.b); paint(fields[4],p.a)
        local pos=p.page*pageBytes+1
        for i=5,#fields do
            local r,g,b=p.text:byte(pos,pos+2)
            paint(fields[i],(r or 0)*65536+(g or 0)*256+(b or 0))
            pos=pos+3
        end
        p.page=(p.page+1)%math.ceil(#p.text/pageBytes)
        display:Show()
    end

    local function observeOwnedCheckpoint(now)
        if not open or (market ~= "faction" and market ~= "neutral") or not WowQuantOwnedCheckpointBody then return end
        local name,realm,house = identity()
        local owner = ForeverProfiteer and ForeverProfiteer.CharKey and ForeverProfiteer:CharKey()
        local lists = ForeverProfiteerDB and ForeverProfiteerDB.auctionsByChar
        local key = market == "neutral" and "bw" or "f"
        local saved = owner and lists and lists[owner] and lists[owner][key]
        local raw = liveOwned[market]
        if not saved or not raw or raw.character ~= name or raw.realm ~= realm or raw.house ~= house
            or not number(house) or not number(saved.at) or raw.at > saved.at or saved.at - raw.at > 3
            or saved.at > now or now - saved.at > 8
            or type(saved.rows) ~= "table" or #saved.rows ~= #raw.rows then return end
        if auctionsAt[market] and saved.at <= auctionsAt[market] then return end
        local confirmations = {}
        for _, proof in ipairs(cancelConfirmations) do
            if market == "faction" and proof.at <= raw.at and raw.at - proof.at <= 90 then
                confirmations[#confirmations+1] = proof
            end
        end
        local data = WowQuantOwnedCheckpointBody(owner,saved,raw,confirmations)
        if not data then return end
        local wire = table.concat({"WQ1",name,realm,house,"owned_checkpoint_v1",saved.at,data},"|")
        if #wire <= 12000 then
            auctionsAt[market], auctionsDirty = saved.at, false
            auctionsPacket = framePacket(wire,nil,saved.at)
            auctionsPacket.cycles = 0
            if checkpointRequestedAt and raw.at >= checkpointRequestedAt then
                checkpointRequestedAt = nil
                if ledgerSubscribed then ledgerDirty = true end
                journalRefresh = true
            end
        end
    end

    local function buildReplayPacket(now, epoch, first, last)
        local captured = ready and db()
        if not captured or not WowQuantAuctionJournalReplay then return nil, "unavailable" end
        local name, realm, house = identity()
        if not name or not realm or not number(house) then return nil, "unmapped_scope" end
        if captured.telemetryEpoch ~= epoch then return nil, "epoch_mismatch" end
        local wire, detail = WowQuantAuctionJournalReplay(
            captured.auctionEvents, name, realm, house, now, epoch, first, last)
        if not wire then return nil, detail or "range_unavailable" end
        local pkt = framePacket(wire, nil, now)
        pkt.cycles = 0
        pkt.epoch = epoch
        pkt.firstSeq = first
        pkt.lastSeq = detail
        pkt.requestedLastSeq = last
        pkt.character = name
        pkt.realm = realm
        pkt.house = house
        return pkt, detail
    end

    local function subscribeLedger()
        if not ledgerSubscribed and ForeverProfiteer and type(ForeverProfiteer.On) == "function" then
            ForeverProfiteer:On("LEDGER_CHANGED", function() ledgerDirty = true end)
            ledgerSubscribed, ledgerDirty = true, true
        end
    end

    local function advance()
        local now = time()
        if not ledgerSubscribed and ledgerStartupUntil and now <= ledgerStartupUntil then subscribeLedger() end
        local change, created = liveMoney[#liveMoney], liveCreated[#liveCreated]
        if not walletTurn and (change ~= lastPriorityChange or created ~= lastPriorityAuction) then
            lastPriorityChange, lastPriorityAuction = change, created
            walletTurn = packet("wallet", packets.wallet)
            packets.wallet = walletTurn
        end
        if walletTurn then
            emit(walletTurn)
            if walletTurn.page == 0 then walletTurn = nil end
            return
        end
        if not personalBankOpenedAt then
            bankPacket, bankReadAt = nil, nil
        elseif ready and WowQuantPersonalBankCheckpoint and now - personalBankOpenedAt >= 1
            and (not bankReadAt or now - bankReadAt >= 2)
            and (not bankPacket or bankPacket.cycles > 0) then
            bankReadAt = now
            local name,realm,house = identity()
            local wire = WowQuantPersonalBankCheckpoint(name,realm,house,now)
            bankPacket = wire and framePacket(wire,nil,now) or nil
            if bankPacket then bankPacket.cycles = 0 end
        end
        if auctionsDirty and (not auctionsPacket or auctionsPacket.cycles > 0) then observeOwnedCheckpoint(now) end
        if merchantOpen and ledgerSubscribed and (not ledgerAt or now - ledgerAt >= 20) then
            ledgerDirty = true
        end
        if ledgerSubscribed and ledgerStartupUntil and now <= ledgerStartupUntil and not ledgerPacket
            and (not ledgerAt or now - ledgerAt >= 3) then
            ledgerDirty = true
        end
        if ledgerDirty and (not ledgerPacket or ledgerPacket.cycles > 0
            or now - ledgerPacket.at > LEDGER_WIRE_SECONDS)
            and (not ledgerAt or ledgerAt < now) then
            ledgerDirty, ledgerAt = false, now
            local name, realm, house = identity()
            local ledger = ForeverProfiteerDB and ForeverProfiteerDB.ledger
            local wire = ready and ledger and WowQuantLedgerCheckpoint
                and WowQuantLedgerCheckpoint(ledger.tx, name, realm, house, now)
            ledgerPacket = wire and framePacket(wire, nil, now) or nil
            if ledgerPacket then
                ledgerPacket.cycles = 0
                ledgerStartupUntil = nil
            end
        end
        if quoteSource ~= liveQuoteScan then
            quoteSource = liveQuoteScan
            quotePacket = quoteSource and framePacket(quoteSource.text, nil, quoteSource.at)
            if quotePacket then quotePacket.cycles = 0 end
        end
        if mailSource ~= liveMailCheckpoint then
            mailSource = liveMailCheckpoint
            if mailSource then
                if ledgerSubscribed then ledgerDirty = true end
                journalRefresh = true
            end
            mailPacket = mailSource and framePacket(mailSource.text, nil, mailSource.at)
            if mailPacket then mailPacket.cycles = 0 end
        end
        local captured = ready and db()
        if captured and WowQuantAuctionJournalCheckpoint and (journalRefresh or captured.auctionSeq ~= journalSeq)
            and (not journalPacket or journalPacket.cycles > 0 or now - journalPacket.at > 45)
            and (not journalAt or journalAt < now) then
            journalSeq, journalAt, journalRefresh = captured.auctionSeq, now, false
            local name,realm,house = identity()
            local wire = WowQuantAuctionJournalCheckpoint(captured.auctionEvents,name,realm,house,now)
            journalPacket = wire and framePacket(wire,nil,now) or nil
            if journalPacket then journalPacket.cycles = 0 end
        end
        if journalReplayPacket and (journalReplayPacket.cycles >= 2 or now - journalReplayPacket.at > REPLAY_PACKET_SECONDS) then
            journalReplayPacket = nil
        end
        priorityTick = (priorityTick + 1) % 8
        if priorityTick % 4 ~= 0 then
            local candidate = quotePacket
            if mailPacket and mailPacket.cycles < 3 and time() - mailPacket.at <= 45
                and (not candidate or candidate.cycles >= 3 or mailPacket.at >= candidate.at) then
                candidate = mailPacket
            end
            if candidate and (candidate.cycles >= 3 or now - candidate.at > 45) then candidate = nil end
            if bankPacket and bankPacket.cycles == 0 and now - bankPacket.at <= 15
                and (not candidate or candidate.cycles > 0) then candidate = bankPacket end
            if auctionsPacket and now - auctionsPacket.at <= 45 and auctionsPacket.cycles < 2
                and (not candidate or candidate.cycles > 0) then
                candidate = auctionsPacket
            end
            -- Complete one ledger cycle ahead of quote retransmissions. Keep
            -- the first message stable across bursts of native events.
            if ledgerPacket and now - ledgerPacket.at <= LEDGER_WIRE_SECONDS
                and ((ledgerPacket.cycles == 0 and (not candidate or candidate.cycles > 0))
                    or (ledgerPacket.cycles == 1 and not candidate)) then
                candidate = ledgerPacket
            end
            if journalPacket and journalPacket.cycles < 2 and now - journalPacket.at <= 45
                and (not candidate or (journalPacket.cycles == 0 and candidate.cycles > 0)) then
                candidate = journalPacket
            end
            if journalReplayPacket and (not candidate or priorityTick == REPLAY_PRIORITY_SLOT) then
                emit(journalReplayPacket)
                if journalReplayPacket.page == 0 then
                    journalReplayPacket.cycles = journalReplayPacket.cycles + 1
                    if journalReplayPacket.cycles >= 2 then journalReplayPacket = nil end
                end
                return
            end
            if candidate then
                emit(candidate)
                if candidate.page == 0 then candidate.cycles = candidate.cycles + 1 end
                return
            end
        end
        for _=1,#kinds do
            turn=turn%#kinds+1
            local kind=kinds[turn]
            local p=packets[kind]
            if not p or p.page==0 then p=packet(kind,p);packets[kind]=p end
            if p then emit(p); return end
        end
        display:Hide()
    end

    local function start()
        if ticker or not C_Timer or not C_Timer.NewTicker then return end
        if not display then
            display=CreateFrame("Frame",nil,UIParent)
            display:SetFrameStrata("TOOLTIP")
            display:EnableMouse(false)
            display:SetSize(cols*size,rows*size)
            local anchor=VoxAzerothTelemetryStrip
            if anchor then display:SetPoint("TOPLEFT",anchor,"TOPRIGHT",4,0)
            else display:SetPoint("TOPLEFT",UIParent,"TOPLEFT",132,-8) end
            for i=1,cols*rows do
                local cell=display:CreateTexture(nil,"OVERLAY")
                cell:SetSize(size,size)
                cell:SetPoint("TOPLEFT",display,"TOPLEFT",((i-1)%cols)*size,-math.floor((i-1)/cols)*size)
                if markers[i] then paint(cell,markers[i]) else fields[#fields+1]=cell end
            end
            display:Hide()
        end
        ledgerAt, ledgerStartupUntil = nil, time() + 15
        subscribeLedger()
        if ledgerSubscribed then ledgerDirty = true end
        if not auctionsSubscribed and ForeverProfiteer and type(ForeverProfiteer.On) == "function" then
            ForeverProfiteer:On("MYAUCTIONS_CHANGED",function() auctionsDirty = true end)
            auctionsSubscribed = true
        end
        ticker=C_Timer.NewTicker(0.20,advance)
    end
    SLASH_WOWQUANTCHECKPOINT1 = "/wqcheckpoint"
    SlashCmdList["WOWQUANTCHECKPOINT"] = function(args)
        local trimmed = type(args) == "string" and args:match("^%s*(.-)%s*$") or ""
        if trimmed == "journal" or trimmed:match("^journal%s") then
            local rest = trimmed:match("^journal%s+(.*)$") or ""
            if rest == "stop" then
                journalReplayPacket = nil
                print("WoW Quant: stopped auction journal replay.")
                return
            end
            local epochStr, firstStr, lastStr = rest:match("^(%d+)%s+(%d+)%s+(%d+)$")
            local epoch = epochStr and tonumber(epochStr)
            local first = firstStr and tonumber(firstStr)
            local last = lastStr and tonumber(lastStr)
            if not epoch or not first or not last or epoch < 1 or first < 1 or last < first
                or epoch >= 10^15 or last >= 10^15 then
                print("WoW Quant: use /wqcheckpoint journal <epoch> <first> <last> (or /wqcheckpoint journal stop).")
                return
            end
            if not ready then
                print("WoW Quant: capture addon is not ready; run an ordinary idle save (/reload or logout) if needed.")
                return
            end
            local now = time()
            local name, realm, house = identity()
            local captured = db()
            if journalReplayPacket and journalReplayPacket.cycles < 2
                and now - journalReplayPacket.at <= REPLAY_PACKET_SECONDS
                and captured.telemetryEpoch == epoch
                and journalReplayPacket.epoch == epoch
                and journalReplayPacket.firstSeq == first
                and (journalReplayPacket.requestedLastSeq == last or journalReplayPacket.lastSeq == last)
                and journalReplayPacket.character == name
                and journalReplayPacket.realm == realm
                and journalReplayPacket.house == house then
                local detail = journalReplayPacket.lastSeq
                local suffix = detail and detail < last and (" (sending " .. first .. ".." .. detail .. ")") or ""
                print("WoW Quant: auction journal replay already in progress for epoch " .. epoch .. " range " .. first .. ".." .. last .. suffix .. ".")
                return
            end
            local pkt, detail = buildReplayPacket(now, epoch, first, last)
            if not pkt then
                print("WoW Quant: cannot replay journal epoch " .. epoch .. " range " .. first .. ".." .. last
                    .. " (" .. tostring(detail) .. "); run an ordinary idle save (/reload or logout) to recover from SavedVariables.")
                return
            end
            journalReplayPacket = pkt
            local suffix = detail < last and (" (sending " .. first .. ".." .. detail .. ")") or ""
            print("WoW Quant: queued auction journal replay for epoch " .. epoch .. " range " .. first .. ".." .. last .. suffix .. ".")
            return
        end
        if ready and ledgerSubscribed and (merchantOpen or args == "ledger") then
            ledgerDirty = true
            journalRefresh = args == "ledger" or journalRefresh
            return
        end
        local auctions = ForeverProfiteer and ForeverProfiteer.MyAuctions
        if not ready or not open or (market ~= "faction" and market ~= "neutral")
            or not auctions or type(auctions.Query) ~= "function" then
            print("WoW Quant: open a merchant or Auction House to refresh the live checkpoint.")
            return
        end
        checkpointRequestedAt = time()
        if ledgerSubscribed then ledgerDirty = true end
        journalRefresh = true
        auctions:Query()
    end
    local events=CreateFrame("Frame")
    events:RegisterEvent("PLAYER_ENTERING_WORLD")
    events:RegisterEvent("PLAYER_LEAVING_WORLD")
    events:SetScript("OnEvent",function(_,event)
        if event=="PLAYER_ENTERING_WORLD" then start()
        else
            if ticker then ticker:Cancel();ticker=nil end
            if display then display:Hide() end
            packets={};inboxOpen=false;liveMoney={};liveCreated={};ledgerPacket=nil;liveBagCheckpoint=nil;auctionsPacket=nil;auctionsAt={};personalBankOpenedAt=nil;merchantOpen=false;bankPacket=nil;bankReadAt=nil;journalPacket=nil;journalSeq=nil;journalRefresh=nil;journalReplayPacket=nil;checkpointRequestedAt=nil;walletTurn=nil;lastPriorityChange=nil;lastPriorityAuction=nil
        end
    end)
end
SLASH_WOWQUANT1 = "/wq"
SlashCmdList["WOWQUANT"] = function()
    local count,events=0,#db().auctionEvents
    for _ in pairs(db().books) do count=count+1 end
    print("WoW Quant: "..count.." captured books and "..events.." passive auction events. Market: "..market..". Use /wqscan with item IDs to send fresh quotes to the live feed.")
    local scan = db().depthScan
    if scan then print("Depth scan "..scan.status..". "..scan.complete.."/"..scan.requested.." complete.") end
    if db().lastError then print("WoW Quant last capture error: "..db().lastError) end
end
