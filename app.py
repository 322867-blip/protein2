from pathlib import Path
from html import escape
import base64
ROOT = Path(__file__).resolve().parent
import zipfile
import json
from functools import lru_cache
PHOTO_INDEX = json.loads((ROOT / "photo_index.json").read_text(encoding="utf-8"))
@lru_cache(maxsize=256)
def image_bytes(name):
    with zipfile.ZipFile(ROOT / PHOTO_INDEX[name]) as archive:
        return archive.read(name)
def photo(name):
    return base64.b64encode(image_bytes(name)).decode("ascii")
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

st.set_page_config(page_title="Protein Crave",page_icon="🍪",layout="wide")
st.markdown("""<style>
.stApp {background:radial-gradient(ellipse at top right,#f9b8dc,transparent 45%),#eff8ff;color:#18345b}
.block-container {max-width:1600px;padding-top:2rem}
.hero {background:linear-gradient(125deg,#205caa 0%,#427fc5 48%,#b33c83 100%);color:#ffffff;padding:4rem;border-radius:32px;margin-bottom:24px;display:flex;align-items:center;gap:2rem;overflow:hidden}.hero-copy{flex:1}.hero img{width:43%;border-radius:18px;object-fit:cover;max-height:350px}@media(max-width:700px){.hero{display:block;padding:1.5rem}.hero img{width:100%}}
.hero h1 {font-size:clamp(2.5rem,6vw,5rem);color:white;line-height:1.05}
.hero p {font-size:1.2rem;color:#fff2a0}
.product {background:#ffffff;border:2px solid #b9d9fa;border-top:6px solid #ffd95c;border-radius:24px;padding:14px;min-height:210px;box-shadow:0 8px 24px #18345b0c}
.product h3 {color:#18345b;font-size:1.1rem}
.cookie {width:100%;aspect-ratio:1.25;object-fit:cover;border-radius:14px;display:block}.product small{color:#315d8c;letter-spacing:.08em}.product h3{min-height:3em} [data-testid="stMetric"]{background:#fff;border:1px solid #b9d9fa;border-radius:18px;padding:18px} [data-baseweb="tab"]{font-weight:700} div.stButton>button{background:#205caa;color:white;border:0;min-height:3rem} div.stButton>button:hover{background:#a52d75;color:white} [data-baseweb="tab-list"]{gap:12px;flex-wrap:wrap;background:#fff0a8;border-radius:16px;padding:8px} [data-baseweb="tab"]{padding:12px 8px}
.price {color:#a52d75;font-size:1.4rem;font-weight:bold}
div.stButton>button {border-radius:12px;font-weight:700}
</style>""",unsafe_allow_html=True)
@st.cache_data
def load():
    return pd.read_csv(Path(__file__).parent/"protein_cookies.csv")
data=load()
bestseller_ids = set(data.nlargest(8,"demo_sales").index)
collection_images = {name: f"{i}.jpg" for i,name in enumerate(data.collection.drop_duplicates())}
@st.cache_resource
def train(names):
    vectorizer=TfidfVectorizer(ngram_range=(1,2))
    matrix=vectorizer.fit_transform(names)
    model=NearestNeighbors(metric="cosine",algorithm="brute").fit(matrix)
    return vectorizer,model
vectorizer,model=train(tuple(data.cookie_name))
if "cart" not in st.session_state:
    st.session_state.cart={}
BOXES = [("Taste Tester Box",6,14.99),("Mystery Flavor Box",8,19.99),("Best Sellers Box",12,29.99),("Birthday Party Box",16,39.99),("Ultimate Party Box",24,54.99),("Celebration Box",48,99.99)]
if "box_cart" not in st.session_state: st.session_state.box_cart={}
def add_box(i):
    st.session_state.box_cart[i]=st.session_state.box_cart.get(i,0)+1
def add(idx):
    st.session_state.cart[idx]=st.session_state.cart.get(idx,0)+1
def card(idx,row,prefix):
    price_html = f"${row.sale_price_usd:.2f}"
    if row.discount_pct:
        price_html = f'<del style="color:#52617a;font-size:.85rem">${row.price_usd:.2f}</del> ${row.sale_price_usd:.2f} <span style="font-size:.8rem;color:#a52d75">{row.discount_pct:.0f}% OFF</span>'
    if idx in bestseller_ids:
        st.caption("★ BEST SELLER · simulated ranking")
    st.markdown(f"""<div class="product"><img class="cookie" alt="Illustrative cookie concept" src="data:image/jpeg;base64,{photo(f"products/{int(idx):04}.jpg")}"><small>SIGNATURE COLLECTION · CONCEPT IMAGE</small><h3>{escape(row.cookie_name)}</h3><p>{escape(row.texture)} · {escape(row.style)}</p><div class="price">{price_html}</div></div>""",unsafe_allow_html=True)
    with st.expander("Nutrition Facts (sample)"):
        st.markdown(f"**Serving size:** 1 cookie ({row.serving_size_g} g)")
        st.markdown(f"### Calories {row.calories}")
        facts = [("Total fat", row.total_fat_g, "g"), ("Saturated fat", row.saturated_fat_g, "g"), ("Cholesterol", row.cholesterol_mg, "mg"), ("Sodium", row.sodium_mg, "mg"), ("Total carbohydrate", row.carbohydrates_g, "g"), ("Dietary fiber", row.dietary_fiber_g, "g"), ("Total sugars", row.total_sugars_g, "g"), ("Added sugars", row.added_sugars_g, "g"), ("Protein", row.protein_g, "g")]
        for label, value, unit in facts:
            st.markdown(f"**{label}** · {value} {unit}")
        st.caption("Fictional sample values, not laboratory-tested or suitable for dietary or allergy decisions.")
    st.button("Add to demo cart",key=f"{prefix}{idx}",on_click=add,args=(int(idx),),use_container_width=True)
st.markdown(f"""<div class="hero"><div class="hero-copy"><small>PROTEIN CRAVE  •  THE COLOR POP BAKERY</small><h1>Cookies, gifts & merch.<br>One sweet discovery.</h1><p>Explore our signature collection, discover bakery favorites, and find your next flavor with AI.</p></div><img alt="Assorted cookie concepts" src="data:image/jpeg;base64,{photo('collection.jpg')}"></div>""",unsafe_allow_html=True)
a,b,c=st.columns(3)
a.metric("Cookie concepts",len(data))
b.metric("Unique flavors",data.flavor.nunique())
c.metric("Collections",data.collection.nunique())
st.info("School demonstration only. Products, prices and nutrition values are fictional. Cookie images are illustrative composites; seasonal cookies may reuse images. Merchandise and boxes use AI-generated concept photography. Box contents are illustrative. No real orders or payments.")
home,best,deals,boxes,seasonal,merch,gifts,shop,ai,cart,about=st.tabs(["Home","★ Best sellers","Deals & specials","Cookie boxes","Seasonal cookies","Merch shop","Gift bundles","Explore cookies","AI flavor finder","Demo shopping cart","About & downloads"])
MERCH = [(f"Protein Crave {color} {name}",price,discount,emoji) for name,price,discount,emoji in [("Mug",12.99,15,"☕"),("Handle tumbler",29.99,20,"🥤"),("Backpack",34.99,15,"🎒"),("T-shirt",19.99,20,"👕"),("Hat",16.99,25,"🧢"),("Hoodie",39.99,15,"🧥")] for color in ["Sky Blue","Sunshine Yellow","Strawberry Pink"]]
GIFTS = [("Taste & Sip Box","6 cookies + mug",24.99,29.99),("Cookie & Tumbler Box","8 cookies + handle tumbler",39.99,49.99),("Campus Box","6 cookies + backpack + hat",54.99,66.99),("Fan Box","12 cookies + T-shirt + hat",54.99,66.99),("Cozy Gift Box","8 cookies + hoodie + mug",59.99,72.99),("Ultimate Party & Merch Box","24 cookies + tumbler + shirt + hat",99.99,121.99)]
if "merch_cart" not in st.session_state: st.session_state.merch_cart={}
def add_merch(kind,i):
    key=(kind,i)
    st.session_state.merch_cart[key]=st.session_state.merch_cart.get(key,0)+1

with home:
    st.header("Welcome to the cookie studio")
    st.write("Discover signature flavors, bakery favorites and limited-time demo specials.")
    x,y,z=st.columns(3)
    x.metric("Featured favorites",len(bestseller_ids))
    y.metric("Special offers",int((data.discount_pct>0).sum()))
    z.metric("Items in your cart",sum(st.session_state.cart.values())+sum(st.session_state.box_cart.values())+sum(st.session_state.merch_cart.values()))
    st.subheader("Discover our signature collection")
    for col,(idx,row) in zip(st.columns(4),data.iloc[[0,200,400,600]].iterrows()):
        with col: card(idx,row,"home")
    st.subheader("Find your flavor")
    st.write("Visit AI flavor finder for personalized flavor and style matches, or Explore cookies to browse the full catalog.")
with best:
    st.header("The bakery favorites")
    st.caption("Ranked by fictional sample sales, not actual customer purchases.")
    featured=data.nlargest(8,"demo_sales")
    for start in range(0,len(featured),4):
        for col,(idx,row) in zip(st.columns(4),featured.iloc[start:start+4].iterrows()):
            with col: card(idx,row,"best")
with deals:
    st.header("Sweet deals")
    st.write("Merchandise: 15–25% off in Merch shop. Cookie and merchandise bundle savings in Gift bundles. Offers do not stack.")
    st.subheader("Buy 3, Get 1 Free")
    st.write("For every four regular-price individual cookies, the lowest-priced eligible cookie is free. Sale cookies and boxes are excluded.")
    st.write("Party box specials are available in the Cookie boxes tab.")
    st.caption("Sample promotions for the demo storefront. Discounts apply automatically in the cart.")
    offers=data[data.discount_pct>0].sort_values("discount_pct",ascending=False)
    tier=st.selectbox("Discount",["All", "15%", "20%", "25%"])
    if tier!="All": offers=offers[offers.discount_pct==int(tier.rstrip("%"))]
    st.write(f"{len(offers)} discounted cookie concepts")
    if len(offers):
        deal_page=st.number_input("Deals page",1,(len(offers)+11)//12,1,key=f"deal_page_{tier}")
        visible=offers.iloc[(deal_page-1)*12:deal_page*12]
        for start in range(0,len(visible),4):
            for col,(idx,row) in zip(st.columns(4),visible.iloc[start:start+4].iterrows()):
                with col: card(idx,row,"deal")
with boxes:
    st.header("Cookie boxes for every occasion")
    st.caption("Assorted fictional cookie selections. Box prices are fixed and excluded from individual-cookie promotions.")
    for start in range(0,len(BOXES),3):
        for col,i in zip(st.columns(3),range(start,min(start+3,len(BOXES)))):
            with col:
                name,count,price=BOXES[i]
                st.image(image_bytes(f"storefront/box_{i}.jpg"),use_container_width=True)
                st.subheader(name)
                st.write(f"{count} assorted cookies · ${price:.2f}")
                st.button("Add box to cart",key=f"box{i}",on_click=add_box,args=(i,),use_container_width=True)
with seasonal:
    st.header("Seasonal cookie studio")
    season=st.selectbox("Holiday or season",sorted(data.loc[data.season!="Year round","season"].unique()))
    selection=data[data.season==season]
    page=st.number_input("Seasonal page",1,(len(selection)+11)//12,1,key="seasonpage")
    visible=selection.iloc[(page-1)*12:page*12]
    for start in range(0,len(visible),4):
        for col,(idx,row) in zip(st.columns(4),visible.iloc[start:start+4].iterrows()):
            with col: card(idx,row,"season")
with merch:
    st.header("Protein Crave merchandise")
    st.caption("Concept merchandise · 15–25% off · generic handle tumblers, not affiliated with Stanley.")
    for start in range(0,len(MERCH),3):
        for col,i in zip(st.columns(3),range(start,min(start+3,len(MERCH)))):
            with col:
                name,price,discount,emoji=MERCH[i]
                color=["#8EC5FF","#FFD95C","#F9B8DC"][i%3]
                st.image(image_bytes(f"storefront/merch_{i}.jpg"),use_container_width=True)
                st.subheader(name); st.markdown(f"~~${price:.2f}~~ **${round(price*(1-discount/100),2):.2f}** · {discount}% OFF")
                st.button("Add merch",key=f"merch{i}",on_click=add_merch,args=("merch",i))
with gifts:
    st.header("Cookie & merchandise gift boxes")
    for start in range(0,len(GIFTS),3):
        for col,i in zip(st.columns(3),range(start,min(start+3,len(GIFTS)))):
            with col:
                name,contents,price,original=GIFTS[i]
                st.image(image_bytes(f"storefront/gift_{i}.jpg"),use_container_width=True)
                st.subheader(name);st.write(contents);st.markdown(f"~~${original:.2f}~~ **${price:.2f}** · Save ${original-price:.2f}")
                st.button("Add gift box",key=f"gift{i}",on_click=add_merch,args=("gift",i))
with shop:
    a,b,c=st.columns(3)
    query=a.text_input("Search cookies")
    collection=b.selectbox("Collection",["All"]+sorted(data.collection.unique()))
    sort=c.selectbox("Sort",["Name","Price: low to high","Price: high to low"])
    filtered=data[data.cookie_name.str.contains(query,case=False,regex=False)]
    if collection!="All":
        filtered=filtered[filtered.collection==collection]
    filtered=filtered.sort_values("cookie_name" if sort=="Name" else "sale_price_usd",ascending=sort!="Price: high to low")
    st.write(f"{len(filtered)} cookie concepts")
    if len(filtered):
        page=st.number_input("Page",1,(len(filtered)+11)//12,1,key=f"page_{query}_{collection}_{sort}")
        for start in range(0,len(filtered.iloc[(page-1)*12:page*12]),4):
            cols=st.columns(4)
            for col,(idx,row) in zip(cols,filtered.iloc[(page-1)*12+start:(page-1)*12+start+4].iterrows()):
                with col: card(idx,row,"shop")
    st.download_button("Download filtered catalog",filtered.to_csv(index=False),"filtered_cookies.csv","text/csv")
with ai:
    st.header("Find a flavor match")
    flavor=st.selectbox("Choose your favorite flavor",sorted(data.flavor.unique()))
    style=st.selectbox("Preferred style",["Original","Bakery","Crunch","Deluxe"])
    budget=st.number_input("Maximum demo price",2.49,10.0,5.0,0.10)
    if st.button("Find matches",type="primary"):
        distances,indices=model.kneighbors(vectorizer.transform([flavor+" "+style]),n_neighbors=len(data))
        results=[int(i) for i in indices[0] if data.iloc[i].sale_price_usd<=budget][:8]
        st.session_state.matches=results
    if "matches" in st.session_state:
        if not st.session_state.matches: st.info("No matches within this budget.")
        for start in range(0,len(st.session_state.matches),4):
            for col,idx in zip(st.columns(4),st.session_state.matches[start:start+4]):
                with col: card(idx,data.iloc[idx],"ai")
with cart:
    st.header("Your demo cart")
    if not st.session_state.cart and not st.session_state.box_cart and not st.session_state.merch_cart: st.caption("Your cart is empty. Explore the collection to add cookies.")
    total=0
    savings=0
    for idx,qty in list(st.session_state.cart.items()):
        row=data.iloc[idx]
        a,b,c=st.columns([3,1,1])
        a.write(row.cookie_name)
        b.write(f"{qty} × ${row.sale_price_usd:.2f}")
        if c.button("Remove",key=f"remove{idx}"):
            del st.session_state.cart[idx]
            st.rerun()
        total+=qty*row.sale_price_usd
        savings+=qty*(row.price_usd-row.sale_price_usd)
    eligible=sorted([float(data.iloc[idx].sale_price_usd) for idx,qty in st.session_state.cart.items() if data.iloc[idx].discount_pct==0 for _ in range(qty)])
    free_count=len(eligible)//4
    promo=round(sum(eligible[:free_count]),2)
    total-=promo
    savings+=promo
    if free_count: st.success(f"Buy 3 Get 1 Free: {free_count} free cookie(s), saving ${promo:.2f}")
    for i,qty in list(st.session_state.box_cart.items()):
        name,count,price=BOXES[i]
        a,b,c=st.columns([3,1,1]); a.write(name); b.write(f"{qty} × ${price:.2f}")
        if c.button("Remove box",key=f"removebox{i}"):
            del st.session_state.box_cart[i]; st.rerun()
        total+=qty*price
    for (kind,i),qty in list(st.session_state.merch_cart.items()):
        if kind=="merch":
            name,original,discount,_=MERCH[i]; price=round(original*(1-discount/100),2)
        else:
            name,_,price,original=GIFTS[i]
        a,b,c=st.columns([3,1,1]);a.write(name);b.write(f"{qty} × ${price:.2f}")
        if c.button("Remove",key=f"remove_{kind}_{i}"):
            del st.session_state.merch_cart[(kind,i)];st.rerun()
        total+=qty*price;savings+=qty*(original-price)
    st.metric("Demo total",f"${total:.2f}")
    st.metric("Demo savings",f"${savings:.2f}")
    if st.button("Simulate checkout",disabled=not (st.session_state.cart or st.session_state.box_cart or st.session_state.merch_cart)):
        st.session_state.cart={}
        st.session_state.box_cart={}
        st.session_state.merch_cart={}
        st.success("Demo order complete. No payment was taken.")
with about:
    st.header("About Protein Crave")
    st.write("The AI uses TF-IDF text features and nearest-neighbor similarity to match flavor and style descriptions. The budget is a strict filter. This is a fictional catalog, with fictional nutrition panels, not a verified nutrition or allergen database.")
    st.download_button("Download all cookies",data.to_csv(index=False),"protein_cookies.csv","text/csv")
