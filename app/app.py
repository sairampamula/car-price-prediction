import pandas as pd
import requests
import streamlit as st
import os

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/predict")

# ── Page config ─────────────────────────────────────────────
st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="centered",
)

# ── Known categories & manufacturer -> model mapping ────────


# ── Load artefacts ──────────────────────────────────────────────────────────────
#@st.cache_resource
# def load_artifacts():
#     # Compatibility shim if preprocessor.pkl was saved on scikit-learn 1.6.x
#     # and loaded on a newer scikit-learn release.
#     if not hasattr(_ct, "_RemainderColsList"):
#         class _RemainderColsList(UserList):
#             pass

#         _ct._RemainderColsList = _RemainderColsList

#     with open("models/preprocessor.pkl", "rb") as f:
#         preprocessor = pickle.load(f)

#     target_pipe = preprocessor.named_transformers_.get("target")
#     if target_pipe is not None and "imputer" in target_pipe.named_steps:
#         imp = target_pipe.named_steps["imputer"]
#         if not hasattr(imp, "_fill_dtype") and hasattr(imp, "statistics_"):
#             imp._fill_dtype = imp.statistics_.dtype

#     model = tf.keras.models.load_model("models/model.keras")
#     return preprocessor, model


# try:
#     preprocessor, model = load_artifacts()
#     artifacts_loaded = True
# except Exception as e:
#     artifacts_loaded = False
#     load_error = str(e)

# ── Known categories & manufacturer -> model mapping ───────────────────────────
MANUFACTURER_MODELS = {
    'acura': ['mdx', 'rdx', 'tl', 'tlx', 'ilx', 'tsx', 'mdx sh-awd w/tech', 'integra', 'mdx sh-awd', 'rl', 'rdx awd', 'rdx sh-awd w/tech', 'mdx touring awd', 'mdx sh-awd w/advance', 'rsx', 'tsx 2.4', 'mdx sh awd', 'tl type s', 'rdx sh-awd', 'mdx sh- sport utility 4d', 'mdx awd', 'rdx tech pkg', 'tl sh-awd w/tech', 'tlx sh-awd v6 w/advance', 'rdx sh-awd w/a-spec', 'mdx sh-awd w/a-spec', 'cl', 'legend', 'mdx sh-awd w/tech w/res', 'tl 3.2', 'ilx sedan 4d', 'tlx w/tech', 'rlx', 'rdx w/tech', '3.2 tl', 'mdx touring w/navi w/res', 'tlx wtechnologya-spec', 'tlx 35l sh-awd', 'nsx', 'ilx w/premium/a-spec pkg', 'mdx sport utility 4d', 'mdx technology', 'tlx type s', 'ilx wpremiumsedan', 'cl type s', 'mdx sh-awd sport utility', 'mdx 3.5l sh-awd suv 4d', 'tlx w/tech gas sedan auto', 'mdx touring', 'integra w/a-spec package'],
    'alfa-romeo': ['romeo giulia', 'romeo stelvio', 'romeo giulia (952) ti q4', 'romeo spider', 'romeo stelvio ti q4', 'romeo giulia ti ~ 68,765', 'romeo tonale', 'romeo spider veloce', 'romeo stelvio base', 'romeo giulia (952) ti', 'romeo giulia sport awd', 'romeo stelvio ti sport', 'romeo', 'romeo stelvio sport', 'romeo 164s'],
    'aston-martin': ['martin db7 vantage', 'martin db9', 'martin dbx', 'martin rapide', 'martin vantage', 'martin db11', 'martin v8 vantage', 'martin', 'martin rapide vh4 s', 'martin s', 'martin vanquish amv03', 'martin vanquish volante', 'martin vantage convertible', 'martin vantage coupe spor', 'martin vantage s'],
    'audi': ['q5', 'q7', 'a4', 'a6', 'a3', 'q3', 'q5 premium plus', 'a5', 'allroad', 'tt', 'sq5', 'q7 quattro premium plus', 'q7 premium plus', 'allroad 2.0t quattro premi', 'q5 quattro premium plus', 's4', 'a7', 's5', 'a4 quattro', 'a4 quattro premium plus', 'a3 premium', 'a8', 'q8', 'q5 2.0t quattro premium plus', 'a8 l', 'a6 quattro premium plus', 'q5 2.0t premium plus', 'a6 3.0t quattro premium plus', 'a4 allroad quattro premium', 'a4 premium', 'a6 premium plus quattro', 's6', 'q7 s line prestige', 'q7 quattro prestige', 'a5 sportback', 'a5 quattro premium plus', 'a4 quattro premium', 'a4 premium plus', 'r8', 'q5 quattro premium', 'a5 premium plus quattro', 'q4 e-tron', 'q7 3.0t quattro prestige', 'q5 3.2 quattro premium plus', 'q3 premium', 'rs 5', 'q5 premium', 'q7 3.0t quattro premium plus', 's5 sportback', 's3'],
    'bmw': ['x5', 'x3', '328i', '3 series', 'x1', '5 series', '528i', '535i', '4 series', 'm3', '320i', 'x5 xdrive35i', '3-series', 'x3 xdrive28i', '330i', '335i', 'x7', 'x1 xdrive28i', 'i4', 'x3 xdrive30i', 'x2', '530i', 'ix', 'm8', '740i', 'z4', 'x4', '3 series 328i xdrive', '325i', 'm4', '750li', 'm8 competition', 'x6', '2 series', 'x5 xdrive40i', '540i', '5-series', '650i', '228i', 'i3', '430i', '7 series', '550i', '750i', '428i', '5 series 528i xdrive', 'z3', '3 series 330i xdrive', 'x3 xdrive35i', '525i'],
    'buick': ['encore', 'enclave', 'lacrosse', 'verano', 'regal', 'encore preferred', 'envision', 'lucerne cxl', 'encore gx', 'enclave leather', 'enclave premium', 'encore premium', 'lucerne', 'lesabre', 'riviera', 'century', 'lacrosse cxl', 'encore convenience', 'enclave cxl', 'enclave essence', 'lacrosse leather', 'lesabre custom', 'skylark', 'envision essence', 'encore leather', 'roadmaster', 'lacrosse premium', 'rendezvous', 'park avenue', 'century custom', 'special', 'enclave premium awd', 'encore gx preferred', 'envision preferred', 'regal t', 'envista', 'enclave convenience', 'electra 225 convertible', 'encore convenience group', 'lesabre limited', 'enclave premium awd 4dr cr', 'verano leather', 'encore gx select', 'encore essence', 'lacrosse cx', 'enclave avenir', 'lucerne cx', 'cascada premium', 'regal premium ii', 'lacrosse essence'],
    'cadillac': ['escalade', 'srx', 'cts', 'deville', 'escalade esv', 'xt5', 'xts', 'dts', 'eldorado', 'ats', 'escalade sport platinu', 'escalade luxury', 'srx luxury', 'ct4-v', 'ct5-v', 'escalade esv premium', 'xt5 luxury', 'xts luxury', 'xt4', 'cts luxury', 'xt5 premium luxury', 'srx luxury collection', 'escalade esv luxury', 'eldorado biarritz', 'escalade premium', 'escalade premium luxury', 'xt6', 'sedan deville', 'ats luxury', 'allante', 'escalade esv premium luxury', 'el dorado', 'ct6', 'fleetwood brougham', 'ats sedan', 'escalade esv platinum', 'escalade-v', 'sts', 'srx performance', 'escalade-v esv', 'seville', 'escalade ext', 'escalade 1500 luxury', 'srx premium', 'xlr', 'ct5', 'lyriq', 'xt6 premium luxury', 'coupe deville', 'xt4 sport'],
    'chevrolet': ['silverado 1500', 'corvette', 'equinox', 'tahoe', 'silverado 2500hd', 'malibu', 'silverado', 'camaro', 'traverse', 'colorado', 'express', 'cruze', 'silverado 1500 lt', 'impala', 'equinox lt', 'suburban', 'malibu lt', 'express 2500 cargo', 'trax', 'silverado 2500', 'silverado 3500hd', 'trailblazer', 'express 2500', 'traverse lt', 'cruze lt', 'express 3500', 'silverado 1500 crew cab', 'blazer', 'tahoe lt', 'silverado 1500 ltz', 'suburban lt', 'equinox ls', 'impala lt', 'el camino', 'bel air', 'suburban 1500', 'silverado 3500', 'corvette convertible', 'sonic', 'avalanche', 'malibu ls', 'express 2500 cargo van', 'silverado 1500 rst', 'cruze ls', 'express 3500 cutaway', 'tahoe ltz', 'sonic lt', 'spark', 'traverse ls', 'silverado hd'],
    'chrysler': ['pacifica', '300', '200', 'pacifica touring l', 'town & country', 'town and country touring', 'voyager', 'town and country', 'voyager lx', 'pt cruiser', 'pacifica limited', 'pacifica touring', '200 limited', 'sebring', 'pacifica hybrid', '200 touring', 'pt cruiser touring', 'town and country touring wheelchair van', 'voyager lx wheelchair van', 'pacifica select', '300 limited', 'town country', '300c', 'sebring convertible', 'pacifica touring l wheelchair van', 'new yorker', 'voyager lxi', 'town and country touring-l', 'town and country limited wheelchair van', 'town and country limited', 'pacifica lx', '300 300s', 'town and country rt', 'pacifica touring l plus', 'pt cruiser limited', 'pacifica select wheelchair van', 'crossfire', '♿braun entervan', '300 s', '200 s', 'pacifica touring plus wheelchair van', 'pt cruiser base/classic', '300s', 'pacifica hybrid sienna odyssey', '300c hemi', 'pacifica touring plus', '200 lx', 'town & country tou', 'sebring touring convertible', 'crossfire 2dr roadster'],
    'datsun': ['280zx', '240z', '280z', '620', '510', 'roadster', 'bluebird', '280 zx', '1600', '28oz', '280z custom', '1600 fairlady', '1200', '620 truck', '720 diesel king cab'],
    'dodge': ['grand caravan', 'charger', 'durango', 'challenger', 'journey', 'grand caravan sxt', 'grand caravan se', 'journey sxt', 'dakota', 'journey se', 'charger r/t', 'charger sxt', 'dart', 'challenger sxt', 'avenger', 'grand caravan rt sxt', 'grand caravan passenger', 'durango sxt', 'grand caravan se wheelchair van', 'challenger r/t', 'charger se', 'durango gt', 'caravan', 'dart sxt', 'durango r/t', 'grand caravan r/t', 'grand caravan gt', 'grand caravan sxt wheelchair van', 'challenger r/t scat pack', 'avenger se', 'caliber', 'charger police', 'journey crossroad', 'neon', 'nitro', 'charger scat pack', 'grand caravan rt se', 'hornet', 'durango crew', 'sprinter 2500', 'dakota slt', 'dart gt', 'challenger srt8', 'dakota slt 4x4', 'durango limited', 'dakota 4x4', 'grand caravan rt', 'dakota sport', 'magnum', 'dart se'],
    'ferrari': ['portofino full service', 'portofino', 'f430', 'testarossa', '458', 'california', 'sf90 stradale', '360', '308 gts', '812 superfast', '488 gtb', '360 modena spider', '365 gts/4 daytona', 'f8 spider', 'f430 spider'],
    'fiat': ['500', '500x', '500l', '500 pop', '500 abarth', '500 sport', '500l easy wheelchair van', '124 spider', '500l trekking', '500e', '500x trekking', '500 ff pop', '500l easy 4dr hatchback sto', '124 spider convertible', '500 turbo', '500c', '500l urbano', '500l easy', '128', '500l lounge', '500x easy', '500 lounge', '500 ff lounge', '500x pop awd'],
    'ford': ['f-150', 'f-250', 'explorer', 'escape', 'f-350', 'mustang', 'f150', 'f150 supercrew cab', 'edge', 'fusion', 'focus', 'transit', 'ranger', 'explorer xlt', 'f250', 'expedition', 'escape se', 'fusion se', 'focus se', 'f-250 super duty - single rear wheel', 'f250 super duty', 'f-150 xlt', 'e-350 econoline', 'bronco', 'transit 250', 'f-350 super duty', 'f350 super duty', 'edge sel', 'f350 super duty crew cab', 'f-250 xlt', 'f250 super duty crew cab', 'transit connect', 'taurus', 'f350', 'f-250 super duty', 'mustang gt', 'transit 350', 'bronco sport', 'f-350 super duty - single rear wheel', 'escape titanium', 'expedition xlt', 'f-550', 'explorer limited', 'f-150 supercrew', 'thunderbird', 'f-350 xlt', 'fiesta', 'f-150 xl', 'f-450', 'econoline'],
    'gmc': ['sierra 1500', 'yukon', 'sierra', 'terrain', 'acadia', 'sierra 2500hd', 'yukon denali', 'yukon xl', 'canyon', 'sierra 1500 slt', 'sierra 3500hd', 'sierra 1500 sle', 'sierra 1500 crew cab', 'sierra 1500 denali', 'sierra 1500 at4', 'acadia denali', 'yukon xl denali', 'sierra 3500', 'savana', 'yukon slt', 'savana 2500 cargo', 'terrain sle', 'sierra 2500', 'terrain slt', 'savana 3500 cutaway', 'savana 3500', 'sierra 3500 denali lifted diesel truck 4x4 loaded', 'sierra 2500hd denali', 'sierra hd', 'sierra 2500 hd crew cab', 'sierra 2500hd at4', 'sierra 3500 hd crew cab', 'acadia slt', 'sierra 1500 fleet/base', 'acadia slt 1', 'yukon xl slt', 'sierra 1500 elevation', 'sierra 2500 denali', 'sierra 3500 at4 lifted diesel truck 4x4 loaded', 'sierra 3500hd denali', 'savana 3500 reefer', 'sierra 3500 denali ultimate lifted diesel truck 4x4 loaded', 'sierra 2500hd denali ultimate', 'envoy', 'terrain sle 2', 'yukon sle', 'terrain sle 1', 'sierra 1500 limited', 'canyon elevation', 'savana 2500'],
    'harley-davidson': ['davidson', 'davidson street glide', 'davidson edition', 'da', '5.4l', 'tri-glide', 'trike', 'v8', 'davidson rocker c', 'roadking', 'fxdci', 'davidson v-rod', '100th anniversary', 'cvo ultra classic electra glide fl', 'davidso road king'],
    'honda': ['civic', 'accord', 'pilot', 'cr-v', 'odyssey', 'civic lx', 'crv', 'accord lx', 'civic ex', 'cr-v ex-l', 'fit', 'accord ex-l', 'cr-v ex', 'pilot ex-l', 'ridgeline', 'odyssey ex-l', 'accord sport', 'hr-v', 'cr-v lx', 'odyssey ex', 'civic si', 'accord sedan', 'accord ex', 'pilot ex', 'passport', 'civic sport', 'odyssey touring', 'accord hybrid', 'element', 'odyssey exl', 'pilot touring', 'civic sedan', 'cr-v hybrid', 'civic type r', 'crv ex awd', 'civic ex-l', 'civic hybrid', 'fit sport', 'accord se', 'pilot lx', 'pilot exl', 'crv ex-l', 'crv ex', 'element ex', 'odyssey lx', 'civic lx sedan', 'hr-v lx', 'hr-v ex', 'crv lx', 'crv lx awd'],
    'hyundai': ['sonata', 'elantra', 'tucson', 'santa fe', 'accent', 'santa fe sport', 'palisade', 'veloster', 'kona', 'ioniq 5', 'genesis', 'elantra se', 'elantra gls', 'sonata se', 'venue', 'elantra gt', 'tucson se', 'sonata limited', 'elantra sel', 'sonata gls', 'santa cruz', 'azera', 'sonata hybrid', 'ioniq 6', 'tucson sel', 'tucson limited', 'azera limited', 'elantra hybrid', 'genesis coupe', 'sonata sel', 'elantra touring', 'elantra limited', 'accent gls', 'entourage', 'santa fe limited', 'veracruz', 'kona sel', 'palisade sel', 'accent se', 'veloster turbo', 'genesis 3.8', 'ioniq 5 se', 'elantra gt hatchback', 'santa fe gls', 'venue limited', 'tucson gls', 'tucson hybrid', 'santa fe se', 'sonata sport', 'equus'],
    'infiniti': ['qx60', 'qx80', 'q50', 'g37', 'qx50', 'g35', 'qx56', 'fx35', 'q60', 'qx30', 'm35', 'qx70', 'jx35', 'qx4', 'ex35', 'i35', 'qx60 awd', 'g', 'qx80 luxe', 'jx', 'g37x awd', 'g35 sedan', 'q40', 'm37', 'qx60 luxe', 'q50 3.0t ~ 57,730', 'fx35 awd', 'q70l', 'i30', 'm45', 'q70', 'qx56 base awd', 'g37 convertible', 'g37 sedan', 'qx', 'g35 coupe', 'ex35 journey', 'qx60 pure', 'q50s', 'qx80 awd', 'g37x', 'g35x awd', 'fx50', 'g35 2dr cpe manual w/le', 'fx45', 'q50 luxe', 'qx55', 'qx60 base', 'qx60 3.5 sport utility awd', 'qx50 luxe'],
    'jaguar': ['f-pace', 'xf', 'xk8', 'xj', 'xj8', 's-type', 'x-type', 'xjs', 'xe', 'f-pace 35t awd supercharged', 'xe r-sport', 'f-pace p250 r-dynamic s', 'f-pace s', 'e-pace', 'xk', 'f-type', 'f-pace premium', 'xk8 convertible', 'f-pace s ~ f pace ~ 73,', 'xkr xkr 100 supercharged', 'xj6', 'fpace', 'f-pace 35t r-sport ~', 'xf premium', 'xj-series', 'xj r-sport', 'xe 25t 60,000 miles', 'f-pace prestige 35t 3.0t awd', 'xjs convertible', 'xj6 sovereign', 'xjr', 'vanden plas', 'xf premium luxury', 'xke', 'x-type 2.5 awd 4dr sedan', 'xk touring', 'e-pace first edition r-dynamic', 'xkr convertible', 'f-type s british design', 'xk 31,997 miles 1 owner', 'xk leather dash issue.', 'xke ii', 'xf 25t premium', 'xj8l', 'f-pace 30t premium', 'xj xjl portfolio', 'xjl', 'f-type r low miles v8', 'ftype', 'f-type r'],
    'jeep': ['wrangler', 'grand cherokee', 'cherokee', 'wrangler unlimited', 'compass', 'grand cherokee limited', 'wrangler sport', 'renegade', 'grand cherokee laredo', 'patriot', 'wrangler unlimited sahara', 'gladiator', 'liberty', 'wrangler unlimited sport', 'wrangler unlimited rubicon', 'wrangler rubicon', 'wrangler sahara', 'cherokee limited', 'patriot sport', 'grand cherokee overland', 'grand cherokee l', 'renegade latitude', 'compass latitude', 'cj5', 'cherokee latitude', 'cj7', 'grand cherokee laredo 4x4', 'compass sport', 'grand cherokee limited 4x4', 'cherokee trailhawk', 'wrangler jk sport', 'liberty sport', 'wrangler 4xe', 'liberty sport 4x4', 'wrangler jk unlimited sport', 'compass limited', 'grand cherokee wk laredo', 'wagoneer', 'gladiator rubicon', 'patriot latitude', 'cherokee latitude plus', 'compass trailhawk', 'wrangler jk unlimited', 'renegade sport', 'grand wagoneer', 'compass latitude 4x4', 'liberty 4x4', 'cherokee sport', 'grand cherokee wk limited', 'commander'],
    'kia': ['soul', 'sorento', 'optima', 'forte', 'sportage', 'telluride', 'rio', 'optima lx', 'sportage lx', 'sedona', 'sorento lx', 'k5', 'seltos', 'optima ex', 'forte lx', 'ev6', 'k5 gt-line', 'sportage ex', 'forte lxs', 'k4', 'forte ex', 'soul plus', 'niro', 'soul +', 'soul gl', 'sorento ex', 'soul base', 'soul lx', 'carnival', 'telluride ex', 'rio lx', 'telluride sx', 'stinger', 'sedona ex', 'sedona lx', 'niro ev', 'spectra', 'telluride s', 'sorento base / lx', 'sorento lx v6', 'cadenza', 'soul s', 'sorento sx', 'sportage lx awd', 'optima sx turbo', 'optima hybrid', 'optima s', 'optima gl', 'k5 lxs', 'sportage hybrid'],
    'land rover': ['lr4', 'discovery', 'ranger sport super charged 5.0l', 'rangerover', 'sport hse luxury'],
    'lexus': ['rx 350', 'es 350', 'rx', 'is', 'es', 'is 250', 'nx', 'sc base', 'gx 470', 'rx 330', 'ls 460', 'gx 460', 'ct 200h', 'es 300', 'gs', 'es350', 'gs 350', 'ls', 'rx 300', 'nx 200t', 'gx', 'sc 430', 'es 330', 'rx 350 awd', 'rx 400h', 'rx 450h', 'rx350', 'ls 430', 'lx 570', 'es 300h', 'sc', 'sc430 convertible', 'gs 300', 'is 300', 'rx330 awd', 'is 250 awd', 'ct', 'es330', 'is 200t', 'lx', 'nx 200t luxury', 'lx 470', 'gx 460 premium', 'rx400h', 'is 350', 'rx330', 'rx350 awd', 'gx470', 'rx450h awd', 'ux'],
    'lincoln': ['mkz', 'mkx', 'navigator', 'town car', 'continental', 'mkc', 'nautilus', 'mks', 'aviator', 'navigator l', 'mkt', 'mkx reserve', 'corsair', 'nautilus reserve', 'corsair reserve', 'mkc ls', 'town car signature', 'navigator reserve', 'mkz hybrid', 'aviator reserve', 'mkc select', 'town car signature limited', 'mkx awd', 'mark lt', 'navigator l reserve', 'nautilus select', 'mkz low miles', 'mark viii', 'mkz awd', 'mkc reserve', 'mark iv', 'zephyr', 'mkx select', 'corsair standard', 'ls', 'navigator select sport', 'navigator base 4dr suv', 'town car executive', 'nautilus awd', 'mkt livery', 'mkc premier', 'ls v8', 'hearse', 'continental mark v', 'navigator select', 'navigator 4wd 4dr', 'capri', 'continental mark iii', 'mks ecoboost', 'navigator l reserve spo'],
    'mazda': ['cx-5', 'mazda3', '3', 'cx-9', 'mazda6', 'mx-5 miata', 'cx-30', '6', 'cx-5 touring', 'cx5', 'cx-5 grand touring', '5', 'cx-7', 'mx5 miata', 'cx-50', 'mazda5', 'cx-9 grand touring', 'mazda3 grand touring/gt', 'mazda3 sedan', 'cx9', 'mazda3 touring/gs', 'mazda3 i touring', 'mazda3 hatchback', 'mx-5', 'tribute', 'cx-90', 'cx-9 touring', 'mazda3 sport/gx', 'cx-5 sport', 'miata', 'mx-5 miata grand touring', 'mx-5 miata rf grand', 'rx7', 'cx-5 grand touring grand touring/gt', 'cx-3 touring/gs', 'mazda3 touring', 'mazda3 i sport', 'mx-5 grand touring', 'mazda3 sport', 'cx 5', 'cx-30 25 s select', 'mazda6 i sport', 'mazdaspeed3', 'cx5 grand touring gas suv', 'cx-3', 'b3000', 'cx-30 25 s select sport', 'protege', 'cx 30', 'cx30'],
    'mercedes-benz': ['c-class', 'e-class', 'sprinter 2500', 's-class', 'sprinter', 'sl-class', 'cla-class', 'glc', 'glc-class', 'gl-class', 'm-class', 'glk-class', 'gle', 'gla-class', 'gle-class', 'metris', 'g-class', 'ml-class', 'benz e350', 'gla', 'benz ml350', 'sl-class amg sl 6', 'gls-class', 'slk-class', 'cla', 'glb-class', 'gl450', 'clk-class', 'e350', 'gls', 'cls-class', 'glk350', 'benz c300', 'benz', 'sprinter 3500', 'benz ml350 4matic', 'eclass', 'cclass', 'gle350', 's550', '560-class', 'a-class', 'c class', 'c 300', 'benz c300 4matic', 'sclass', 'e320', 'c300', 'glb', 'gls 450'],
    'mercury': ['grand marquis', 'sable', 'grand marquis ls', 'mariner', 'cougar', 'mountaineer', 'milan', 'grand marquis gs', 'monterey', 'cougar xr7', 'comet', 'cougar 408 stroker', 'milan premier', 'marauder', 'sable ls premium', 'capri', 'mystique', 'milan premier fwd', 'mariner premier', 'marineer', 'cougar v6', 'mariner premier 4x4', 'montego', 'mountaineer luxury', 'sable ls', 'grand marquee'],
    'mini': ['cooper', 'countryman', 'cooper s', 'hardtop', 'clubman', 'van', 'cooper countryman', 'cooper convertible', 'countryman cooper s all4', 't campervan', 'cooper hardtop 2 door', 'cooper s countryman', 'cooper clubman', 'cooper s convertible', 'hardtop 2 door', 'clubman john cooper works', 'hardtop 4 door', 'dump truck -', 'cooper countryman s awd', 'cooper clubman s', 'cooper hardtop', 'cooper hardtop 4 door', 'cooper countryman s', 'cooper base 2dr hatchback', 'paceman', 'countryman s', 'convertible', 't camper van', 't garageable campervan', 'coupe', 'cooper s hardtop', 'cooper base 2dr hatchback s', 'cooper coupe s *lemon law', 'cooper countryman s all 4', 'cooper countryman s all4', 'cooper hatchback 2d', 'bus', 'cooper roadster', 'cooper s clubman', 'cooper clubman cooper 56,', 'cooper countryman s 4wd', 'cooper coupe', 'cooper s hardtop 2 door', 'countryman cooper leather', 'cooper s roadster', 'truck', 't garageable awd campervan', 'cooper s countryman all4', 'countryman cooper s', 'cooper paceman'],
    'mitsubishi': ['outlander', 'outlander sport', 'eclipse cross', 'lancer', 'mirage', 'eclipse', 'mirage g4', 'galant', 'outlander sport se', 'lancer evolution', 'endeavor', 'montero', 'outlander es', 'mirage es', 'fuso', 'raider', 'delica', 'outlander sport es', 'outlander awd hybrid', 'outlander sel', 'outlander sport es/se', 'fuso box truck', 'lancer evolution gsr', 'outlander se', 'eclipse spyder', 'outlander es sport', 'minicab', 'mirage g4 es', 'outlander phev', '3000gt', 'eclipse gs', 'galant es', 'mirage es hatchback', 'pajero', 'outlander gt', 'eclipse gt', 'fuso fe160', 'lancer es', 'lancer evolution mr', 'lancer gts', 'fuso fg 4x4 dump', 'raider ls', 'outlander sport se 4d', 'galant fe', 'fuso fec92s', 'mighty max', 'eclipse se', 'ex', 'galant fesedan', 'montero limited'],
    'morgan': ['+8', 'plus 4', 'plus 8'],
    'nissan': ['altima', 'rogue', 'sentra', 'pathfinder', 'frontier', 'murano', 'versa', 'maxima', 'titan', 'armada', 'rogue sv', 'xterra', 'rogue sport', 'altima 2.5 s', 'leaf', 'sentra sv', 'nv200', 'altima 2.5 sv', 'nv', 'juke', 'kicks', 'frontier crew cab', 'rogue s', 'versa note', 'rogue sl', 'versa sv', 'sentra s', 'altima sr', 'murano sl', 'rogue sv awd', 'pathfinder sl', 'frontier king cab', 'rogue select', 'altima sv', 'titan crew cab', 'quest', '350z', '370z', 'altima s', 'altima 2.5 sl', 'altima 2.5 sr', 'armada platinum', 'versa s', 'sentra sr', 'frontier sv', 'rogue sl awd', 'xterra 4x4', 'cube', 'murano s', 'murano sl awd'],
    'pontiac': ['gto', 'firebird', 'vibe', 'g6', 'grand prix', 'solstice', 'firebird trans am', 'trans am', 'bonneville', 'catalina', 'lemans', 'solstice convertible', 'grand am', 'torrent', 'g6 gt', 'fiero', 'firebird formula', 'g8', 'firebird coupe', 'gto coupe', 'g8 gt', 'trans am comp t/a', 'grand prix gt', 'montana', 'fiero gt', 'firebird trans am ws6', 'firebird convertible', 'g5', 'super cheif', 'grand prix sedan', 'sunfire', 'parisienne', 'solstice gxp', 'formula', 'solstice gxp turbo', 'sunfire gt convertible', 'vibe base', 'vibe awd', 'grand am se1', 'grand prix gtp', 'g6 gtp', 'g3', 'chieftain', 'aztek', 'chieftain catalina ht', 'bonneville se', 'gto 4 spd tri-power', 'firebird 1969', 'gto base gas coupe auto'],
    'porsche': ['911', 'cayenne', 'macan', 'boxster', 'panamera', 'macan s', '911 carrera', 'cayenne s', 'cayman', 'boxster s', 'taycan', 'cayenne coupe', 'macan s awd', 'cayenne turbo', '914', 'cayenne gts', '911 carrera cabriolet', '911 carrera 4s', 'macan gts', '911 gt3 s/c', '356 speedster replica', 'cayenne platinum', '911 gt3 2dr coupe', '911 turbo s 2dr cabrio', 'panamera 4', 'cayenne awd 4dr', 'cayenne awd', 'macan turbo', '911 turbo', '911 carrera s', 'macan s sport utility 4', 'panamera 4dr hb s', '718 boxster', '911 / 993 carrera air', 'carrera 3.2l coupe', 'panamera 4s', 'cayenne type 92a s', '928', 'panamera s', 'panamera e-hybrid', 'cayman s', 'gt3', 'cayenne diesel', 'cayenne s hybrid low', 'cayenne platinum edition', 'panamera gts', 'macan type 95b macan', '356', '911 964 carrera targa', 'carrera 3.2l 83k miles'],
    'ram': ['1500', '2500', '3500', 'promaster 2500', '1500 crew cab', '2500 laramie', 'promaster 3500', '1500 slt', '1500 laramie', '1500 classic', 'promaster cargo van', 'promaster 1500', '2500 slt', '2500 st', '1500 quad cab', '1500 st', '2500 crew cab', '5500 4x4crew cab 1971 in', 'promaster city', 'promaster', '1500 big horn', '1500 tradesman', '2500 tradesman', '2500 slt laramie', '5500', '1500 4x4', '3500 sltquad cablb', '1500 trx', '3500 slt', '3500 tradesman', '2500 quad cab', '1500 sport', '3500 crew cab', '2500 big horn', '3500 laramie', 'promaster 2500 high roof', '2500 4x4', '1500 laramie 4x4', 'promaster 3500 high roof', 'promaster city tradesman', '5500 4x2 2dr regular cab', '2500 mega cab', 'dr', '2500 sltquad cabsb', '1500 big horn/lonestar', '2500 sltquad cablb', '2500 laramie 4x4', '1500 rebel', '1500 classic tradesman', 'promaster city cargo van'],
    'rover': ['sport', 'evoque', 'discovery', 'velar', 'discovery sport', 'lr4', 'defender 110 s', 'defender', 'defender 110 p635 oc', 'p530 aut', 'defender 110', 'hse', 'sport hse', 'lr2', 'lr3', 'evoque dynamic awd', 'supercharged', 'range sport se', 'lr4 hse', 'range velar s', 'defender 130', 'sport hs', 'range se', 'discovery sport hse', 'discovery s', 'evoque pure premium', 'velar r', 'lr4 hse sport utilit', 'defender 90', 'sport 3.', 'lr4 4wd third row se', 'range evoque se', 'evoque se', 'velar s', 'range velar belgravia', 'range sport dynamic', 'velar r-dynamic', 'range sport hse', 'sport 1-', 'sport supercharged', 'sport hse awd', 'supercharged awd', 'premium', 'autobiog', 'discovery sport se', 'discovery se', 'discovery sport s', 'discovery 1-owner hs', 'defender 110 v8', 'evoque sport'],
    'saturn': ['vue', 'ion', 'aura xe', 'sky', 'vue hybrid', 'outlook', 'vue xe', 'aura xr', 'aura', 'sl2', 'sl', 'vue awd', 'sky redline', 'sl1', 'l200', 'outlook awd suv', 'ion sedan level 2 - auto', 'vue xr', 'outloo xr', 'astra xr', 'sky convertible w/ auto trans', 'outlook 1/2 ton xe', 'lw2', 'ion sedan level 2', 'outlook xr'],
    'subaru': ['outback', 'forester', 'impreza', 'crosstrek', 'legacy', 'wrx', 'xv crosstrek', 'ascent', 'outback 2.5i limited', 'forester 2.5i premium', 'outback 2.5i premium', 'legacy 2.5i premium', 'brz', 'crosstrek 2.0i premium', 'forester 2.5i limited', 'forester awd', 'outback premium', 'crosstrek premium', 'forester premium', 'impreza wrx', 'outback limited', 'outback 2.5i limited awd', 'forester touring', 'outback 3.6r limited', 'outback 2.5i premium awd', 'crosstrek limited', 'outback 2.5i', 'forester 2.5x', 'impreza 2.0i premium', 'b9 tribeca', 'crosstrek 2.0i limited', 'impreza wagon', 'wrx sti', 'forester 2.0xt touring', 'xv crosstrek 2.0i limited', 'impreza wrx sti', 'forester 2.5x premium', 'forester 2.5i touring', 'forester 2.5i premium awd', 'wrx premium', 'impreza sport', 'forester 2.5x limited', 'outback limited awd', 'forester limited', 'outback 25i premium', 'ascent touring', 'ascent limited', 'ascent premium', 'tribeca', 'forester 2.5i'],
    'tesla': ['model 3', 'model y', 'model s', 'model x', '3', 'model y long range', 's', 'model 3 long range', 'model y performance', 'y', 'x', 'model s 85', 'model x 75 d--1 owner-battery warranty avail', 'model 3 awd long range se', 'model 3 awd long range w/boost', 'cybertruck', 'model x 75d..battery replaced 97% of new', 'model y performance w/121k miles', 'model s 70', 'model 3 standard', 'model 3 long range rwd w/108 k mi--250 range', 'model x long range', 'model x p90d', 'model 3 long range sedan', 'model 3 - long range', 'model s plaid', 'model y performance suv', 'model y long range dual', 'model s long range', 'model 3 base', 'model x base', 'model y performance sport', 'model 3 standard range', 'model s p85d', 'model s 75', 'model 3 standard sedan', 'model s computer 3', 'model 3 rear-wheel drive', 'model 3 base electric auto', 'model s 75d', 'model s performance free', 'model y long range awd', 'model 3 standard range pl'],
    'toyota': ['camry', 'tacoma', 'corolla', 'rav4', 'sienna', '4runner', 'prius', 'highlander', 'tundra', 'tacoma double cab', 'camry le', 'corolla le', 'sienna le', 'camry se', 'tundra sr5', 'fj cruiser', 'sequoia', 'avalon', 'tacoma sr5', 'rav4 le', 'tundra crewmax', 'rav4 hybrid', 'rav4 xle', 'prius v', '4runner sr5', 'highlander limited', 'camry hybrid', 'sienna xle', 'venza', 'land cruiser', 'tacoma 4wd', 'prius hybrid', 'tundra double cab', 'yaris', 'rav4 limited', 'highlander hybrid', '4runner limited', 'tacoma access cab', 'prius c', 'sequoia sr5', 'tacoma trd sport', 'tundra limited', 'corolla s', 'camry xle', 'corolla cross', 'corolla l/le', '4runner sr5 4x4', 'sienna xle limited mobili', 'matrix', 'sienna xle wheelchair van'],
    'volkswagen': ['jetta', 'tiguan', 'passat', 'beetle', 'atlas', 'golf', 'gti', 'taos', 'jetta se', 'golf gti', 'touareg', 'jetta s', 'golf sportwagen', 'passat se', 'id.4', 'jetta sportwagen', 'tiguan 4-motion', 'tiguan se', 'golf alltrack', 'new beetle', 'atlas cross sport', 'eurovan', 'cc', 'vanagon', 'golf r', 'vanagon westfalia', 'eurovan camper', 'eos', 'karmann ghia', 'bus', 'tiguan se 4motion', 'bug', 'passat 1.8t r-line', 'tiguan s', 'passat komfort', 'atlas se', 'rabbit', 'jetta sportwagen tdi', 'beetle convertible', 'cc sport', 'atlas 36l v6 se', 'jetta sedan', 'passat s', 'passat tdi', 'jetta gli', 'taos 15t se', 'atlas 20t sel', 'beetle coupe', 'touareg v6', 'cc luxury'],
    'volvo': ['xc90', 'xc60', 's60', 'xc40', 'xc70', 's80', 'c70', 's60 t5', 'c40 recharge', 'v60', 's40', 's90', 'v70', 'xc60 t6 awd', 'xc90 t6 momentum', 'c30', 'v50', 'c30 t5', 'xc70 awd', 'v60 cross country', 'xc60 t6', '240', 'xc60 awd', 'xc90 awd', 'xc90 awd suv', 'c70 convertible', 'xc70 3.2', '850', 'xc90 momentum', 'xc60 xc 60', 'xc60 t5 inscription', 'xc60 awd t5 dynamic', 'ex90', 'xc90 t6 momentum awd', 'xc90 inscription', 'vnl', 'truck wg fuller transmission/rockwell rear a', 'xc60 t5 premier', 'truck vnl', 's40 2.4l', 'ex40', 'xc90 t6 inscription', 'v70 wagon', '850 estate glt', 'ex30', 'v90 cross country', 's60 awd', 's70', 'xc90 t6 momentum 7 passeng', 's40 2.4i'],
}

MANUFACTURERS = list(MANUFACTURER_MODELS.keys())

CONDITIONS = ["salvage", "fair", "good", "excellent", "like new", "new"]
CYLINDERS = [
    "3 cylinders", "4 cylinders", "5 cylinders", "6 cylinders",
    "8 cylinders", "10 cylinders", "12 cylinders", "other",
]
FUELS = ["gas", "diesel", "hybrid", "electric", "other"]
TITLE_STATUSES = ["clean", "rebuilt", "salvage", "lien", "missing", "parts only"]
TRANSMISSIONS = ["automatic", "manual", "other"]
DRIVES = ["4wd", "fwd", "rwd"]
VEHICLE_TYPES = [
    "SUV", "sedan", "pickup", "truck", "coupe", "hatchback", "convertible",
    "wagon", "van", "mini-van", "offroad", "bus", "other", "unknown",
]
PAINT_COLORS = [
    "white", "black", "silver", "grey", "blue", "red",
    "green", "brown", "custom", "orange", "yellow", "purple",
]

STATE_NAMES = {
    "ak": "Alaska",
    "al": "Alabama",
    "ar": "Arkansas",
    "az": "Arizona",
    "ca": "California",
    "co": "Colorado",
    "ct": "Connecticut",
    "dc": "District of Columbia",
    "de": "Delaware",
    "fl": "Florida",
    "ga": "Georgia",
    "hi": "Hawaii",
    "ia": "Iowa",
    "id": "Idaho",
    "il": "Illinois",
    "in": "Indiana",
    "ks": "Kansas",
    "ky": "Kentucky",
    "la": "Louisiana",
    "ma": "Massachusetts",
    "md": "Maryland",
    "me": "Maine",
    "mi": "Michigan",
    "mn": "Minnesota",
    "mo": "Missouri",
    "ms": "Mississippi",
    "mt": "Montana",
    "nc": "North Carolina",
    "nd": "North Dakota",
    "ne": "Nebraska",
    "nh": "New Hampshire",
    "nj": "New Jersey",
    "nm": "New Mexico",
    "nv": "Nevada",
    "ny": "New York",
    "oh": "Ohio",
    "ok": "Oklahoma",
    "or": "Oregon",
    "pa": "Pennsylvania",
    "ri": "Rhode Island",
    "sc": "South Carolina",
    "sd": "South Dakota",
    "tn": "Tennessee",
    "tx": "Texas",
    "ut": "Utah",
    "va": "Virginia",
    "vt": "Vermont",
    "wa": "Washington",
    "wi": "Wisconsin",
    "wv": "West Virginia",
    "wy": "Wyoming",
}
STATES = list(STATE_NAMES.keys())

# ── UI ─────────────────────────────────────────────────────────────────────────
st.title("🚗 Car Price Prediction")
st.markdown(
    "Enter vehicle details below to estimate the **used car market price (USD)** "
    "using the trained Artificial Neural Network."
)

# if not artifacts_loaded:
#     st.error(
#         f"⚠️ Could not load model artefacts. "
#         f"Make sure `preprocessor.pkl` and `model.keras` are in the same "
#         f"directory as this script.\n\n`{load_error}`"
#     )
#     st.stop()

st.divider()

# ── Input Controls (outside st.form so Model list updates immediately) ─────────
st.subheader("Vehicle Details")

col1, col2 = st.columns(2)

with col1:
    year = st.number_input(
        "Model Year", min_value=1900, max_value=2027, value=2019, step=1
    )
    manufacturer = st.selectbox(
        "Manufacturer",
        MANUFACTURERS,
        index=MANUFACTURERS.index("ford"),
        format_func=str.title,
    )
    available_models = MANUFACTURER_MODELS.get(manufacturer, [])
    model_choice = st.selectbox(
        "Model",
        available_models + ["Other (enter manually)"],
        key=f"model_{manufacturer}",
    )
    custom_model = ""
    if model_choice == "Other (enter manually)":
        custom_model = st.text_input(
            "Custom Model Name",
            value="",
            placeholder="e.g. civic sport, accord ex-l",
        )
    condition = st.selectbox(
        "Condition",
        CONDITIONS,
        index=CONDITIONS.index("good"),
        format_func=str.title,
    )
    cylinders = st.selectbox(
        "Cylinders",
        CYLINDERS,
        index=CYLINDERS.index("6 cylinders"),
    )
    fuel = st.selectbox(
        "Fuel Type",
        FUELS,
        index=FUELS.index("gas"),
        format_func=str.title,
    )
    odometer = st.number_input(
        "Odometer (miles)", min_value=0.0, max_value=500000.0, value=65000.0, step=500.0
    )

with col2:
    title_status = st.selectbox(
        "Title Status",
        TITLE_STATUSES,
        index=TITLE_STATUSES.index("clean"),
        format_func=str.title,
    )
    transmission = st.selectbox(
        "Transmission",
        TRANSMISSIONS,
        index=TRANSMISSIONS.index("automatic"),
        format_func=str.title,
    )
    drive = st.selectbox(
        "Drive Type",
        DRIVES,
        index=DRIVES.index("4wd"),
        format_func=str.upper,
    )
    vehicle_type = st.selectbox(
        "Vehicle Type",
        VEHICLE_TYPES,
        index=VEHICLE_TYPES.index("SUV"),
    )
    paint_color = st.selectbox(
        "Paint Color",
        PAINT_COLORS,
        index=PAINT_COLORS.index("white"),
        format_func=str.title,
    )
    state = st.selectbox(
        "State",
        STATES,
        index=STATES.index("ca"),
        format_func=lambda s: f"{s.upper()} - {STATE_NAMES[s]}",
    )
    seller_type = st.selectbox(
        "Seller Type",
        ["dealer", "owner"],
        index=0,
        format_func=str.title,
    )
    image_count = st.slider("Listing Image Count", 0, 24, 10)

c_flag1, c_flag2, c_flag3 = st.columns(3)
with c_flag1:
    delivery_available = int(st.checkbox("Delivery Available", value=False))
with c_flag2:
    odometer_broken = int(st.checkbox("Odometer Broken", value=False))
with c_flag3:
    odometer_rolled_over = int(st.checkbox("Odometer Rolled Over", value=False))

submitted = st.button("🔍 Predict Car Price", type="primary", use_container_width=True)

# ── Prediction ──────────────────────────────────────────────────────────────────
if submitted:
    selected_model = (
        custom_model.strip().lower()
        if model_choice == "Other (enter manually)" and custom_model.strip()
        else ("unknown" if model_choice == "Other (enter manually)" else model_choice)
    )

    car= {
        "year": float(year),
        "manufacturer": manufacturer,
        "model": selected_model,
        "condition": condition,
        "cylinders": cylinders,
        "fuel": fuel,
        "odometer": float(odometer),
        "title_status": title_status,
        "transmission": transmission,
        "drive": drive,
        "type": vehicle_type,
        "paint_color": paint_color,
        "state": state,
        "seller_type": seller_type,
        "image_count": int(image_count),
        "delivery_available": delivery_available,
        "odometer_broken": odometer_broken,
        "odometer_rolled_over": odometer_rolled_over,
    }

    try:
        response = requests.post(API_URL, json=car, timeout=30)
        response.raise_for_status()      # stops here if the API returned an error
        predicted_price = response.json()["predicted_price"]          # read "predicted_price" from response.json()

        st.divider()
        st.subheader("Result")

        col_r1, col_r2 = st.columns(2)
        with col_r1:
            st.metric("Estimated Price", f"${predicted_price:,.2f}")
        with col_r2:
            st.metric("Odometer", f"{odometer:,.0f} mi")

        st.success(
            f"💰 **Estimated Vehicle Value: ${predicted_price:,.2f}** "
            f"({int(year)} {manufacturer.title()} {selected_model.title()})",
            icon="✅",
        )

        with st.expander("View input features"):
            st.json(car)

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# ── Footer ──────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Model: 3-layer neural network (64 units/layer, ReLU, HeUniform, Adam lr=0.0065, MAE loss) "
    "trained on the vehicles_clean dataset."
)


with st.expander("📊 Data drift report"):
    if os.path.exists("logs/drift_report.csv"):
        st.dataframe(pd.read_csv("logs/drift_report.csv"))
    else:
        st.info("No report yet. Run: python src/drift.py")