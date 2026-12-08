from pathlib import Path
import pytest

def runtime(setup=""):
    lupa=pytest.importorskip('lupa')
    lua=lupa.LuaRuntime(unpack_returned_tuples=True)
    lua.execute('''
    testFrame={}
    function testFrame:SetScript(k,v) self[k]=v end
    function testFrame:RegisterEvent(e) end
    function CreateFrame() return testFrame end
    function time() return 10000 end
    function UnitFactionGroup() return "Alliance" end
    function UnitName() return "Steve" end
    function GetNormalizedRealmName() return "" end
    function GetRealmName() return "" end
    function GetMoney() return 200000 end
    C_Map={GetBestMapForUnit=function() return 1453 end}
    C_Item={GetItemMaxStackSizeByID=function() return 1 end}
    SlashCmdList={}
    ForeverProfiteerServerData={realms={["?-Alliance"]=111}}
    C_AuctionHouse={
      GetNumOwnedAuctions=function() return 0 end,
      GetOwnedAuctionInfo=function(i) return nil end,
      GetNumCommoditySearchResults=function(id) return 2 end,
      GetCommoditySearchResultInfo=function(id,i)
        return {unitPrice=100*i,quantity=10,numOwnerItems=i==1 and 4 or 0,
                containsOwnerItem=i==1,containsAccountItem=false}
      end,
      HasFullCommoditySearchResults=function(id) return true end,
      GetNumItemSearchResults=function(key) return 1 end,
      GetItemSearchResultInfo=function(key,i) return {buyoutAmount=1000,quantity=3,
        containsOwnerItem=false,containsAccountItem=false,auctionID=2} end,
      HasFullItemSearchResults=function(key) return true end
    }
    ''')
    lua.execute(setup)
    addon = Path(__file__).parents[1] / "addon/WowQuantCapture"
    lua.execute((addon / "CommodityQuote.lua").read_text())
    lua.execute((addon / "Capture.lua").read_text())
    lua.execute('testFrame.OnEvent(testFrame,"ADDON_LOADED","WowQuantCapture"); testFrame.OnEvent(testFrame,"AUCTION_HOUSE_SHOW")')
    return lua


def test_passive_posting_wallet_reports_creation_and_money_events():
    lua = runtime("""
        local function noop() end
        frames, cells = {}, {}
        function CreateFrame()
            local frame = {RegisterEvent=noop,SetFrameStrata=noop,EnableMouse=noop,
                SetSize=noop,SetPoint=noop,Show=noop,Hide=noop,
                SetScript=function(self,key,fn) self[key]=fn end}
            function frame:CreateTexture()
                local n=#cells+1
                cells[n]=0
                return {SetPoint=noop,SetSize=noop,SetColorTexture=function(_,r,g,b)
                    cells[n]=math.floor(r*255+0.5)*65536+math.floor(g*255+0.5)*256+math.floor(b*255+0.5)
                end}
            end
            frames[#frames+1]=frame
            if #frames==1 then testFrame=frame end
            return frame
        end
        C_Timer={NewTicker=function(_,fn) tickWire=fn;return {Cancel=noop} end}
    """)
    lua.execute("""
        frames[2]:OnEvent('PLAYER_ENTERING_WORLD')
        testFrame:OnEvent('AUCTION_HOUSE_AUCTION_CREATED',382132632)
        function GetMoney() return 199999 end
        testFrame:OnEvent('PLAYER_MONEY')
        tickWire()
        local words={}
        for i=1,48 do
            if i~=1 and i~=16 and i~=33 then words[#words+1]=cells[i] end
        end
        local bytes={}
        for i=5,#words do
            local v=words[i]
            bytes[#bytes+1]=string.char(math.floor(v/65536),math.floor(v/256)%256,v%256)
        end
        postingWire=table.concat(bytes):sub(1,words[1])
    """)
    assert lua.globals().postingWire == "WQ1|Steve|?|111|wallet|10000|1,10000,199999|382132632,10000"


def auction_events(lua):
    rows=lua.globals().WowQuantDB.auctionEvents
    return [rows[i] for i in range(1,len(rows)+1)]

def depth_scan_runtime():
    lua = runtime()
    lua.execute("""
    searches, pages = {}, {}
    throttleReady = true
    C_Timer = {NewTicker=function(_, callback)
        tickDepth = callback
        return {Cancel=function() tickDepth=nil end}
    end}
    C_AuctionHouse.MakeItemKey=function(id) return {itemID=id} end
    C_AuctionHouse.IsThrottledMessageSystemReady=function() return throttleReady end
    C_AuctionHouse.SendSearchQuery=function(key) searches[#searches+1]=key.itemID end
    C_AuctionHouse.RequestMoreItemSearchResults=function(key) pages[#pages+1]=key.itemID end
    """)
    return lua


def test_one_command_scans_distinct_exact_books_in_order():
    lua = depth_scan_runtime()
    lua.execute("""
    assert(#searches == 0)
    SlashCmdList.WOWQUANTDEPTH("2835 2840 2835")
    assert(#searches == 1 and searches[1] == 2835)
    testFrame.OnEvent(testFrame,"COMMODITY_SEARCH_RESULTS_UPDATED",2835)
    throttleReady = false
    tickDepth()
    assert(#searches == 1)
    throttleReady = true
    tickDepth()
    assert(#searches == 2 and searches[2] == 2840)
    testFrame.OnEvent(testFrame,"COMMODITY_SEARCH_RESULTS_UPDATED",2840)
    """)
    saved = lua.globals().WowQuantDB
    assert saved.depthScan.status == "finished"
    assert saved.depthScan.complete == 2
    assert saved.books["c:2835"].complete
    assert saved.books["c:2840"].complete


def test_depth_scan_pages_matching_results_and_preserves_incomplete_ownership():
    lua = depth_scan_runtime()
    lua.execute("""
    C_AuctionHouse.HasFullItemSearchResults=function() return false end
    SlashCmdList.WOWQUANTDEPTH("123 124")
    testFrame.OnEvent(testFrame,"ITEM_SEARCH_RESULTS_UPDATED",{itemID=125})
    tickDepth()
    assert(#pages == 0 and #searches == 1)
    testFrame.OnEvent(testFrame,"ITEM_SEARCH_RESULTS_UPDATED",{itemID=123})
    assert(WowQuantDB.books["i:123:0"].complete == false)
    tickDepth()
    assert(#pages == 1 and pages[1] == 123)
    testFrame.OnEvent(testFrame,"ITEM_SEARCH_RESULTS_UPDATED",{itemID=123})
    tickDepth()
    assert(#pages == 1 and #searches == 1)
    C_AuctionHouse.HasFullItemSearchResults=function() return true end
    testFrame.OnEvent(testFrame,"ITEM_SEARCH_RESULTS_UPDATED",{itemID=123})
    tickDepth()
    C_AuctionHouse.GetCommoditySearchResultInfo=function() return {unitPrice=1,quantity=10} end
    testFrame.OnEvent(testFrame,"COMMODITY_SEARCH_RESULTS_UPDATED",124)
    """)
    saved = lua.globals().WowQuantDB
    assert saved.depthScan.status == "finished"
    assert saved.depthScan.complete == 1
    assert saved.depthScan.failed[1] == 124
    assert not saved.books["c:124"].complete


def test_depth_scan_stops_for_a_concurrent_browse():
    lua = depth_scan_runtime()
    lua.execute("""
    SlashCmdList.WOWQUANTDEPTH("123 124")
    testFrame.OnEvent(testFrame,"AUCTION_HOUSE_BROWSE_RESULTS_UPDATED")
    assert(tickDepth == nil and #searches == 1)
    """)
    assert lua.globals().WowQuantDB.depthScan.status.startswith("stopped")


def test_research_retains_selected_books_without_requesting_searches():
    lua = depth_scan_runtime()
    lua.execute('''
    assert(WowQuantDB.depthResearchBooks == nil)
    SlashCmdList.WOWQUANTRESEARCH("2835")
    assert(#searches == 0)
    testFrame.OnEvent(testFrame,"COMMODITY_SEARCH_RESULTS_UPDATED",2835)
    testFrame.OnEvent(testFrame,"COMMODITY_SEARCH_RESULTS_UPDATED",2840)
    function time() return 10045 end
    testFrame.OnEvent(testFrame,"COMMODITY_SEARCH_RESULTS_UPDATED",2835)
    SlashCmdList.WOWQUANTRESEARCH("stop")
    function time() return 10090 end
    testFrame.OnEvent(testFrame,"COMMODITY_SEARCH_RESULTS_UPDATED",2835)
    assert(#searches == 0)
    ''')
    saved = lua.globals().WowQuantDB
    assert len(saved.depthResearchBooks) == 2
    assert [saved.depthResearchBooks[i].ts for i in (1, 2)] == [10000, 10045]
    assert saved.books['c:2835'].ts == 10090


def test_passive_capture_with_minimal_read_only_api():
    lua=runtime()
    lua.execute('testFrame.OnEvent(testFrame,"COMMODITY_SEARCH_RESULTS_UPDATED",2836)')
    book=lua.globals().WowQuantDB.books['c:2836']
    assert book['house']==111 and book['market']=='faction'
    assert book['complete'] is True
    assert book['ownershipSafe'] is True
    assert book['tiers'][1]['own']==10
    assert book['tiers'][1]['unbuyable'] is True
    assert book['tiers'][2]['own']==0
    # No trading/query API exists in this harness: accidental calls would fail.
    assert lua.globals().WowQuantDB.lastError is None

def test_variant_and_grouped_auction_capture():
    lua=runtime()
    lua.execute('testFrame.OnEvent(testFrame,"ITEM_SEARCH_RESULTS_UPDATED",{itemID=123,itemSuffix=5})')
    book=lua.globals().WowQuantDB.books['i:123:5']
    assert book['variant'] is True
    assert book['tiers'][1]['qty']==1 and book['tiers'][1]['price']==1000
    assert book['tiers'][1]['indivisible'] is True
    assert book['tiers'][1]['unresolvedQuantity']==2
    assert book['unresolvedGroupedItemQuantity']==2


def test_purchase_success_signals_capture_only_known_event_identity():
    lua=runtime()
    lua.execute('''
      C_AuctionHouse.GetItemSearchResultInfo=function(key,i)
        return {buyoutAmount=1000,quantity=3,containsOwnerItem=false,
                containsAccountItem=false,
                auctionID=2,itemLink="|Hitem:123:0|h[Test]|h"}
      end
      testFrame.OnEvent(testFrame,"ITEM_SEARCH_RESULTS_UPDATED",{itemID=123,itemSuffix=0})
      testFrame.OnEvent(testFrame,"AUCTION_HOUSE_PURCHASE_COMPLETED",2)
      testFrame.OnEvent(testFrame,"COMMODITY_PURCHASE_SUCCEEDED")
    ''')
    rows=auction_events(lua)
    item=next(row for row in rows if row['kind']=='purchase_succeeded')
    commodity=next(row for row in rows
                   if row['kind']=='commodity_purchase_succeeded')
    assert item['identified'] is True and item['auctionID']==2
    assert item['item']==123 and item['quantity']==1 and item['unitPrice']==1000
    assert commodity['identified'] is False
    assert commodity['item'] is None

def test_unknown_market_never_inferred_to_faction():
    lua=runtime()
    lua.execute('C_Map.GetBestMapForUnit=function() return 99999 end; testFrame.OnEvent(testFrame,"AUCTION_HOUSE_SHOW"); testFrame.OnEvent(testFrame,"COMMODITY_SEARCH_RESULTS_UPDATED",1)')
    assert lua.globals().WowQuantDB.books['c:1']['market']=='unknown'

def test_missing_completeness_and_unknown_ownership_fail_closed():
    lua=runtime()
    lua.execute('C_AuctionHouse.HasFullCommoditySearchResults=nil; C_AuctionHouse.GetCommoditySearchResultInfo=function() return {unitPrice=100,quantity=3,containsOwnerItem=true} end; testFrame.OnEvent(testFrame,"COMMODITY_SEARCH_RESULTS_UPDATED",1)')
    book=lua.globals().WowQuantDB.books['c:1']
    assert book['complete'] is False and book['tiers'][1]['own']==3


def test_same_account_results_are_explicitly_unbuyable():
    lua=runtime()
    lua.execute('''
      C_AuctionHouse.GetCommoditySearchResultInfo=function()
        return {unitPrice=100,quantity=3,numOwnerItems=0,
                containsOwnerItem=false,containsAccountItem=true}
      end
      C_AuctionHouse.GetNumCommoditySearchResults=function() return 1 end
      testFrame.OnEvent(testFrame,"COMMODITY_SEARCH_RESULTS_UPDATED",1)
    ''')
    book=lua.globals().WowQuantDB.books['c:1']
    tier=book['tiers'][1]
    assert book['complete'] is True and book['ownershipSafe'] is True
    assert tier['containsAccountItem'] is True
    assert tier['unbuyable'] is True and tier['own']==3


def test_stackable_item_preserves_one_indivisible_auction():
    lua=runtime()
    lua.execute('''
      C_Item.GetItemMaxStackSizeByID=function() return 20 end
      C_AuctionHouse.GetItemSearchResultInfo=function(key,i)
        return {buyoutAmount=1000,quantity=3,containsOwnerItem=false,
                containsAccountItem=false,auctionID=2,
                itemLink="|Hitem:123:0|h[Test]|h"}
      end
      testFrame.OnEvent(testFrame,"ITEM_SEARCH_RESULTS_UPDATED",{itemID=123,itemSuffix=0})
    ''')
    book=lua.globals().WowQuantDB.books['i:123:0']
    tier=book['tiers'][1]
    assert tier['qty']==3 and tier['auctionID']==2
    assert tier['auctionCount']==1 and tier['indivisible'] is True
    assert book['unresolvedGroupedItemQuantity']==0

def test_wallet_login_zero_does_not_erase_recorded_cash():
    lua=runtime()
    lua.execute('testFrame.OnEvent(testFrame,"PLAYER_MONEY")')
    assert lua.globals().WowQuantDB.wallets['Steve']['amount']==200000
    lua.execute('GetMoney=function() return 0 end; testFrame.OnEvent(testFrame,"PLAYER_LOGOUT")')
    assert lua.globals().WowQuantDB.wallets['Steve']['amount']==200000
    lua.execute('testFrame.OnEvent(testFrame,"PLAYER_MONEY")')
    assert lua.globals().WowQuantDB.wallets['Steve']['amount']==0

def test_mailbox_amounts_and_completeness():
    lua=runtime()
    lua.execute('''
      GetInboxNumItems=function() return 2,2 end
      GetInboxHeaderInfo=function(i) return nil,nil,"Auction House","Sale",500*i end
      GetInboxInvoiceInfo=function(i) return "seller" end
      testFrame.OnEvent(testFrame,"MAIL_INBOX_UPDATE")
    ''')
    mail=lua.globals().WowQuantDB.mailboxes['Steve']
    assert mail['complete'] is True and mail['money']==1500 and mail['ahMoney']==1500


def test_owned_auction_baseline_and_quantity_and_status_transitions():
    lua=runtime()
    lua.execute('''
      ownedRows={{auctionID=501,itemKey={itemID=2836},quantity=10,
        buyoutAmount=125,status=0,timeLeftSeconds=7200}}
      C_Item.GetItemMaxStackSizeByID=function(id) return id==2836 and 200 or 1 end
      C_AuctionHouse.GetNumOwnedAuctions=function() return #ownedRows end
      C_AuctionHouse.GetOwnedAuctionInfo=function(i) return ownedRows[i] end
      testFrame.OnEvent(testFrame,"OWNED_AUCTIONS_UPDATED")
    ''')
    rows=auction_events(lua)
    assert lua.globals().WowQuantDB.version==2
    assert rows[0]['kind']=='owned_snapshot' and rows[0]['baseline'] is True
    assert rows[0]['auctions'][1]['auctionID']==501
    assert rows[0]['auctions'][1]['unitPrice']==125
    assert rows[0]['auctions'][1]['total']==1250

    lua.execute('''
      ownedRows[1].quantity=6
      testFrame.OnEvent(testFrame,"OWNED_AUCTIONS_UPDATED")
      ownedRows[1].status=1
      ownedRows[1].buyoutAmount=750
      testFrame.OnEvent(testFrame,"OWNED_AUCTIONS_UPDATED")
    ''')
    rows=auction_events(lua)
    decrease=next(row for row in rows if row['kind']=='quantity_decrease')
    sold=next(row for row in rows if row['kind']=='sold_status')
    assert decrease['beforeQuantity']==10 and decrease['afterQuantity']==6
    assert decrease['units']==4
    assert sold['beforeStatus']==0 and sold['afterStatus']==1
    assert sold['unitPrice']==125 and sold['total']==750


def test_created_and_cancelled_signals_are_joined_to_passive_transitions():
    lua=runtime()
    lua.execute('''
      ownedRows={}
      C_AuctionHouse.GetNumOwnedAuctions=function() return #ownedRows end
      C_AuctionHouse.GetOwnedAuctionInfo=function(i) return ownedRows[i] end
      testFrame.OnEvent(testFrame,"OWNED_AUCTIONS_UPDATED")
      testFrame.OnEvent(testFrame,"AUCTION_HOUSE_AUCTION_CREATED")
      ownedRows[1]={auctionID=702,itemKey={itemID=1205},quantity=1,
        buyoutAmount=900,status=0,timeLeftSeconds=3600}
      testFrame.OnEvent(testFrame,"OWNED_AUCTIONS_UPDATED")
      testFrame.OnEvent(testFrame,"AUCTION_CANCELED",702)
      ownedRows={}
      testFrame.OnEvent(testFrame,"OWNED_AUCTIONS_UPDATED")
    ''')
    rows=auction_events(lua)
    assert any(row['kind']=='created_signal' for row in rows)
    assert any(row['kind']=='appeared' and row['auctionID']==702 for row in rows)
    assert any(row['kind']=='cancelled_signal' and row['auctionID']==702 for row in rows)
    assert any(row['kind']=='disappeared_after_cancel' and row['auctionID']==702
               for row in rows)


def test_seller_mail_settlement_is_detailed_and_deduplicated():
    lua=runtime()
    lua.execute('''
      GetInboxNumItems=function() return 1,1 end
      GetInboxHeaderInfo=function(i)
        return nil,nil,"Auction House","Auction successful: Copper Bar",12345,nil,29.5
      end
      GetInboxInvoiceInfo=function(i)
        return "seller","Copper Bar","Buyer",0,12500,600,755,nil,nil,nil,5
      end
      testFrame.OnEvent(testFrame,"MAIL_INBOX_UPDATE")
      testFrame.OnEvent(testFrame,"MAIL_INBOX_UPDATE")
    ''')
    settlements=[row for row in auction_events(lua) if row['kind']=='mail_settlement']
    assert len(settlements)==1
    row=settlements[0]
    assert row['itemName']=='Copper Bar' and row['other']=='Buyer'
    assert row['quantity']==5 and row['money']==12345
    assert row['buyout']==12500 and row['deposit']==600 and row['consignment']==755


def test_buyer_mail_arrival_is_detailed_and_deduplicated():
    lua=runtime()
    lua.execute('''
      GetInboxNumItems=function() return 1,1 end
      GetInboxHeaderInfo=function(i)
        return nil,nil,"Auction House","Auction won: Runecloth",0,nil,29.5
      end
      GetInboxInvoiceInfo=function(i)
        return "buyer","Runecloth","Seller",0,159,0,0,nil,nil,nil,1
      end
      GetInboxItemLink=function(i,attachment)
        return "|Hitem:14047:0:0:0|h[Runecloth]|h"
      end
      testFrame.OnEvent(testFrame,"MAIL_INBOX_UPDATE")
      testFrame.OnEvent(testFrame,"MAIL_INBOX_UPDATE")
    ''')
    arrivals=[row for row in auction_events(lua)
              if row['kind']=='buyer_mail_arrival']
    assert len(arrivals)==1
    assert arrivals[0]['item']==14047 and arrivals[0]['quantity']==1
    assert arrivals[0]['buyout']==159 and arrivals[0]['money']==0


def test_identical_seller_mails_preserve_occurrence_count_across_refreshes():
    lua=runtime()
    lua.execute('''
      GetInboxNumItems=function() return 2,2 end
      GetInboxHeaderInfo=function(i)
        return nil,nil,"Auction House","Auction successful: Copper Bar",12345,nil,29.5
      end
      GetInboxInvoiceInfo=function(i)
        return "seller","Copper Bar","Buyer",0,12500,600,755,nil,nil,nil,5
      end
      testFrame.OnEvent(testFrame,"MAIL_INBOX_UPDATE")
      testFrame.OnEvent(testFrame,"MAIL_INBOX_UPDATE")
    ''')
    settlements=[row for row in auction_events(lua) if row['kind']=='mail_settlement']
    assert len(settlements)==2


def test_missing_seller_mail_quantity_stays_unknown():
    lua=runtime()
    lua.execute('''
      GetInboxNumItems=function() return 1,1 end
      GetInboxHeaderInfo=function(i)
        return nil,nil,"Auction House","Auction successful",12345,nil,29.5
      end
      GetInboxInvoiceInfo=function(i)
        return "seller","Copper Bar","Buyer",0,12500,600,755
      end
      testFrame.OnEvent(testFrame,"MAIL_INBOX_UPDATE")
    ''')
    row=next(row for row in auction_events(lua)
             if row['kind']=='mail_settlement')
    assert row['quantity'] is None


def test_seller_mail_dedupe_is_scoped_to_character_realm_and_house():
    lua=runtime()
    lua.execute('''
      GetInboxNumItems=function() return 1,1 end
      GetInboxHeaderInfo=function(i)
        return nil,nil,"Auction House","Auction successful",12345,nil,29.5
      end
      GetInboxInvoiceInfo=function(i)
        return "seller","Copper Bar","Buyer",0,12500,600,755,nil,nil,nil,5
      end
      testFrame.OnEvent(testFrame,"MAIL_INBOX_UPDATE")
      GetNormalizedRealmName=function() return "OtherRealm" end
      ForeverProfiteerServerData.realms["OtherRealm-Alliance"]=112
      testFrame.OnEvent(testFrame,"MAIL_INBOX_UPDATE")
    ''')
    settlements=[row for row in auction_events(lua)
                 if row['kind']=='mail_settlement']
    assert len(settlements)==2
    assert {row['realm'] for row in settlements}=={'?','OtherRealm'}


def test_personal_auction_event_journal_is_bounded():
    lua=runtime()
    lua.execute('''
      for i=1,2005 do
        testFrame.OnEvent(testFrame,"AUCTION_HOUSE_AUCTION_CREATED")
      end
    ''')
    rows=auction_events(lua)
    assert len(rows)==2000
    assert rows[0]['seq']==6 and rows[-1]['seq']==2005


def test_complete_commodity_scan_uses_capture_pages():
    from wowquant.live_quote import decode_scan
    from zlib import adler32

    lua = runtime("""
        local function noop() end
        frames, cells = {}, {}
        function CreateFrame()
            local frame = {RegisterEvent=noop,SetFrameStrata=noop,EnableMouse=noop,
                SetSize=noop,SetPoint=noop,Show=noop,Hide=noop,
                SetScript=function(self,key,fn) self[key]=fn end}
            function frame:CreateTexture()
                local n=#cells+1
                cells[n]=0
                return {SetPoint=noop,SetSize=noop,SetColorTexture=function(_,r,g,b)
                    cells[n]=math.floor(r*255+0.5)*65536+math.floor(g*255+0.5)*256+math.floor(b*255+0.5)
                end}
            end
            frames[#frames+1]=frame
            if #frames==1 then testFrame=frame end
            return frame
        end
        C_Timer={NewTicker=function(period,fn)
            if period==0.20 then tickWire=fn else tickDepth=fn end
            return {Cancel=noop}
        end}
        C_AuctionHouse.MakeItemKey=function(id) return {itemID=id} end
        C_AuctionHouse.SendSearchQuery=noop
    """)
    lua.execute("""
        frames[2]:OnEvent('PLAYER_ENTERING_WORLD')
        SlashCmdList.WOWQUANTDEPTH("3860 3858")
        testFrame:OnEvent('COMMODITY_SEARCH_RESULTS_UPDATED',3860)
        tickDepth()
        testFrame:OnEvent('COMMODITY_SEARCH_RESULTS_UPDATED',3858)
        function wireWords()
            tickWire()
            local words={}
            for i=1,48 do
                if i~=1 and i~=16 and i~=33 then words[#words+1]=cells[i] end
            end
            return words
        end
    """)
    pages = {}
    for _ in range(8):
        words = list(lua.globals().wireWords().values())
        length, page, high, low, *body = words
        raw = b"".join(word.to_bytes(3, "big") for word in body)
        if raw.startswith(b"WQ1|Steve|?|111|commodity_scan_v1|") or (page and pages):
            pages[page] = raw
            if len(pages) == (length + 122) // 123:
                packet = b"".join(pages[index] for index in sorted(pages))[:length]
                assert adler32(packet) == high << 16 | low
                break
    else:
        raise AssertionError("No complete quote packet was emitted")
    decoded = decode_scan(packet, character="Steve", realm="?", house=111, faction="Alliance",
                          now=10000, maximum_age=900)
    assert decoded["items"] == [3860, 3858]
    assert decoded["books"][3860]["tiers"]["1"]["own"] == 10
