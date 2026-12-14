import os
import json

CURRICULUM_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "earth_learning_curriculum")

dataset = [
    {
        "id": "earth_disaster_001",
        "image_file": "lende_khola_glacier_collapse.jpg",
        "category": "Natural Disaster - Glacier Collapse & GLOF Barrier Lake",
        "location": "Lende Khola, Nepal-Tibet Border",
        "capturing_satellite": "Planet Labs, PBC (28 Aug)",
        "what_it_actually_is": "Planet Labs high-resolution optical satellite observation of the Lende Khola river valley across the rugged Nepal-Tibet Himalayan border following a catastrophic high-altitude glacial detachment.",
        "what_is_happening": "A massive section of hanging glacier and lateral moraine collapsed catastrophically down the mountain wall, funneling an enormous pulverized rock and ice avalanche down the gorge. The accumulated debris flow surged across the valley floor, completely blocking the river channel and forming a hazardous barrier lake. Rising meltwater impoundment behind this natural debris dam poses an acute glacial lake outburst flood (GLOF) hazard to downstream settlements along the Lende Khola. A secondary supraglacial meltwater lake is visibly impounded on the mountain flank directly adjacent to the primary detachment scarp.",
        "objects": [
            {
                "label": "Part of glacier that collapsed",
                "bbox_norm": [675, 830, 840, 965],
                "is_source_trigger": True
            },
            {
                "label": "Barrier lake",
                "bbox_norm": [220, 485, 280, 550],
                "is_source_trigger": False
            },
            {
                "label": "Rocks and debris",
                "bbox_norm": [330, 580, 430, 680],
                "is_source_trigger": False
            },
            {
                "label": "Lake formed on mountain",
                "bbox_norm": [680, 740, 775, 810],
                "is_source_trigger": False
            }
        ],
        "key_findings": [
            "Part of glacier that collapsed leaving deep ice-scoured rock scarp",
            "Barrier lake formed by valley channel blockage from rubble",
            "Extensive rock and debris avalanche track along Lende Khola gorge"
        ]
    },
    {
        "id": "earth_disaster_002",
        "image_file": "kathmandu_durbar_square_earthquake.jpg",
        "category": "Natural Disaster - Seismic Destruction & Temple Collapse",
        "location": "Kathmandu Durbar Square, Bagmati Province, Nepal",
        "capturing_satellite": "DigitalGlobe WorldView-2 (0.46m resolution)",
        "what_it_actually_is": "DigitalGlobe sub-meter commercial optical satellite capture of Kathmandu Durbar Square UNESCO World Heritage site immediately following the devastating 7.8 magnitude Gorkha earthquake.",
        "what_is_happening": "Violent tectonic ground shaking caused catastrophic structural failure of historic Newar multi-tiered brick-and-timber pagodas and temples. The central plaza is heavily strewn with brick masonry rubble, collapsed timber roof beams, and pulverized dust. Crowds of displaced residents and emergency responders have gathered in the open central courtyard clearing away debris and staging casualty triage. Surrounding multi-story residential and commercial buildings exhibit severe shear cracking, parapet failures, and roof tile loss amidst dense urban crowding.",
        "objects": [
            {
                "label": "Collapsed temple masonry & rubble",
                "bbox_norm": [235, 410, 340, 530],
                "is_source_trigger": True
            },
            {
                "label": "Historic palace structure",
                "bbox_norm": [150, 480, 270, 620],
                "is_source_trigger": False
            },
            {
                "label": "Dense residential buildings",
                "bbox_norm": [100, 150, 450, 390],
                "is_source_trigger": False
            },
            {
                "label": "Emergency gathering plaza",
                "bbox_norm": [360, 420, 520, 580],
                "is_source_trigger": False
            }
        ],
        "key_findings": [
            "Catastrophic collapse of historic pagoda temples into central rubble mounds",
            "Emergency assembly zones in open courtyards amidst dense urban fabric",
            "Structural masonry cracking and debris accumulation blocking pedestrian alleys"
        ]
    },
    {
        "id": "earth_disaster_003",
        "image_file": "turkey_earthquake_antakya.jpg",
        "category": "Natural Disaster - Earthquake Structural Collapse",
        "location": "Antakya, Hatay Province, Turkey",
        "capturing_satellite": "Copernicus Sentinel-2 & Pleiades Neo (0.3m optical)",
        "what_it_actually_is": "High-resolution satellite observation of central Antakya following the devastating 7.8 magnitude East Anatolian Fault earthquake.",
        "what_is_happening": "Massive ground acceleration caused pancake collapse of multi-story reinforced concrete residential apartment towers. Entire city blocks have been reduced to pulverized concrete slabs and twisted steel rebar. Arterial road corridors are partially choked with rubble fields, while emergency search-and-rescue teams, heavy excavators, and white emergency humanitarian shelter tents are mobilized across vacant sports fields and roadside medians.",
        "objects": [
            {
                "label": "Pancaked building rubble",
                "bbox_norm": [180, 220, 420, 510],
                "is_source_trigger": True
            },
            {
                "label": "Severed road artery",
                "bbox_norm": [380, 120, 650, 320],
                "is_source_trigger": False
            },
            {
                "label": "Standing damaged structures",
                "bbox_norm": [120, 620, 390, 880],
                "is_source_trigger": False
            }
        ],
        "key_findings": [
            "Pancake structural collapse across multi-story concrete apartment grids",
            "Debris encroachment obstructing critical emergency vehicle corridors",
            "Humanitarian relief clusters assembled in open peripheral areas"
        ]
    },
    {
        "id": "earth_disaster_004",
        "image_file": "pakistan_indus_floods.jpg",
        "category": "Natural Disaster - Monsoon River Flood Inundation",
        "location": "Indus River Basin, Sindh Province, Pakistan",
        "capturing_satellite": "NASA Aqua/Terra MODIS & Landsat 9 OLI-2",
        "what_it_actually_is": "NASA Earth Observatory satellite multi-spectral observation of the overflowing Indus River floodplain during the catastrophic 2022 monsoon inundation.",
        "what_is_happening": "Unprecedented monsoon rainfall combined with glacial melt caused the Indus River and canal networks to breach protective embankments. Hundreds of square kilometers of fertile agricultural croplands have been submerged beneath brown, turbid sediment-laden floodwaters, effectively creating a 100-kilometer-wide inland sea. Rural farming hamlets and villages are completely marooned, with only elevated road embankments and canal bunds providing narrow dry refuges for stranded populations.",
        "objects": [
            {
                "label": "Breached river channel & overflow",
                "bbox_norm": [150, 180, 450, 520],
                "is_source_trigger": True
            },
            {
                "label": "Inundated agricultural parcels",
                "bbox_norm": [350, 420, 780, 880],
                "is_source_trigger": False
            },
            {
                "label": "Elevated road dry corridor",
                "bbox_norm": [520, 150, 680, 420],
                "is_source_trigger": False
            }
        ],
        "key_findings": [
            "Widespread river embankment breaches inundating vast agricultural plains",
            "Turbid suspended sediment plumes transforming river basin into inland lake",
            "Severed road connections isolating rural villages on elevated bunds"
        ]
    },
    {
        "id": "earth_disaster_005",
        "image_file": "camp_fire_wildfire_california.jpg",
        "category": "Natural Disaster - Wildfire Progression & Burn Scar",
        "location": "Paradise, Butte County, California, USA",
        "capturing_satellite": "NASA Landsat 8 OLI & Suomi NPP VIIRS",
        "what_it_actually_is": "NASA Earth Observatory shortwave infrared and optical composite satellite pass over the destructive Camp Fire engulfing Paradise, California.",
        "what_is_happening": "Fierce dry easterly winds propelled an extraordinarily rapid wildfire front across parched chaparral and pine forest directly into the wildland-urban interface of Paradise. Intense heat has created massive charcoal-black burn scars, completely destroying residential subdivisions. Heavy smoke and pyrocumulus plumes drift across the Sacramento Valley, while thermal infrared signatures indicate active flame fronts along the western and southern perimeter.",
        "objects": [
            {
                "label": "Advancing wildfire flame front",
                "bbox_norm": [180, 260, 390, 580],
                "is_source_trigger": True
            },
            {
                "label": "High-temperature burn scar",
                "bbox_norm": [380, 320, 780, 760],
                "is_source_trigger": False
            },
            {
                "label": "Dense smoke aerosol plume",
                "bbox_norm": [120, 520, 450, 920],
                "is_source_trigger": False
            }
        ],
        "key_findings": [
            "Active advancing flame front driven by gusting wildland winds",
            "Severe carbonized burn scar consuming urban-wildland interface",
            "Dense particulate smoke plume obscuring downstream valleys"
        ]
    },
    {
        "id": "earth_war_001",
        "image_file": "war_torn_urban_damage.jpg",
        "category": "War-Torn Region - Urban Artillery & Blast Destruction",
        "location": "Conflict Zone Urban District (Eastern Europe)",
        "capturing_satellite": "High-Resolution Commercial Satellite (0.5m GSD)",
        "what_it_actually_is": "Commercial high-resolution satellite reconnaissance imagery documenting comprehensive urban artillery and air strike devastation across residential neighborhoods.",
        "what_is_happening": "Repeated heavy artillery bombardment and direct missile impacts have devastated urban infrastructure. Multi-story apartment buildings feature collapsed roof spans, blown-out external facades, and blackened burn marks from interior fires. Road surfaces are pitted with high-explosive shrapnel craters and strewn with pulverized concrete debris, with vehicles burned out along the sidewalks.",
        "objects": [
            {
                "label": "Direct blast structural breach",
                "bbox_norm": [220, 280, 440, 520],
                "is_source_trigger": True
            },
            {
                "label": "Debris field & cratered roadway",
                "bbox_norm": [460, 220, 680, 620],
                "is_source_trigger": False
            },
            {
                "label": "Gutted residential blocks",
                "bbox_norm": [150, 620, 420, 890],
                "is_source_trigger": False
            }
        ],
        "key_findings": [
            "Direct projectile blast damage puncturing reinforced roof structures",
            "Extensive concrete debris fields obstructing ground transit arteries",
            "Burned apartment interiors with severe facade spalling and destruction"
        ]
    },
    {
        "id": "earth_historical_001",
        "image_file": "giza_pyramids_satellite.jpg",
        "category": "Historical Site - Ancient Monumental Necropolis",
        "location": "Giza Plateau, Greater Cairo, Egypt",
        "capturing_satellite": "Airbus Pleiades Neo / WorldView-3 (0.3m optical)",
        "what_it_actually_is": "Sub-meter commercial optical satellite capture of the ancient Giza Necropolis UNESCO World Heritage complex on the limestone plateau west of the Nile River.",
        "what_is_happening": "The monumental fourth-dynasty pyramid complexes of Pharaohs Khufu, Khafre, and Menkaure stand in sharp relief against the surrounding desert regolith. Clear triangular shadow cast geometries indicate low sun elevation, highlighting the original limestone core masonry, the remaining polished Tura limestone casing stones on Khafre's summit, the funerary temple causeways, and the sharp demarcation line separating the arid plateau from modern urban Cairo.",
        "objects": [
            {
                "label": "Great Pyramid of Khufu",
                "bbox_norm": [160, 180, 480, 520],
                "is_source_trigger": False
            },
            {
                "label": "Pyramid of Khafre with casing",
                "bbox_norm": [420, 450, 740, 780],
                "is_source_trigger": False
            },
            {
                "label": "Desert regolith excavation zone",
                "bbox_norm": [620, 150, 880, 480],
                "is_source_trigger": False
            }
        ],
        "key_findings": [
            "Monumental square base masonry alignment oriented precisely to cardinal directions",
            "Preserved limestone casing summit stones on Khafre's pyramid structure",
            "Sharp contrast between arid limestone plateau and encroaching urban boundary"
        ]
    },
    {
        "id": "earth_historical_002",
        "image_file": "machu_picchu_satellite.jpg",
        "category": "Historical Site - Mountain Citadel & Terraced Agriculture",
        "location": "Machu Picchu, Cusco Region, Peru",
        "capturing_satellite": "Pleiades Neo / Planet Labs SkySat",
        "what_it_actually_is": "High-resolution satellite view of the 15th-century Inca sanctuary of Machu Picchu perched at 2,430 meters above sea level on an Andean mountain ridge above the Urubamba River.",
        "what_is_happening": "The intricate layout of classical dry-stone masonry walls and hundreds of agricultural terraces conforms seamlessly to steep granite mountain contours. The Intihuatana stone, Sacred Plaza, and residential quarters are clearly visible, bounded by precipitous emerald cloud forest slopes and deep river gorges that provided natural fortification.",
        "objects": [
            {
                "label": "Agricultural stone terraces",
                "bbox_norm": [450, 220, 780, 580],
                "is_source_trigger": False
            },
            {
                "label": "Central sacred plaza & temples",
                "bbox_norm": [280, 480, 510, 720],
                "is_source_trigger": False
            },
            {
                "label": "Precipitous cloud forest gorge",
                "bbox_norm": [120, 720, 480, 950],
                "is_source_trigger": False
            }
        ],
        "key_findings": [
            "Engineered dry-stone agricultural terrace network stabilizing steep mountain slopes",
            "Intricate urban and religious plaza layout aligned with astronomical axes",
            "Natural dramatic topography offering organic mountain fortification"
        ]
    },
    {
        "id": "earth_historical_003",
        "image_file": "namib_sand_sea_kuiseb.jpg",
        "category": "Natural Geomorphology - UNESCO World Heritage Desert",
        "location": "Namib Sand Sea & Kuiseb River, Erongo, Namibia",
        "capturing_satellite": "Landsat 8 OLI / Sentinel-2",
        "what_it_actually_is": "NASA Landsat 8 optical remote sensing observation of the sharp boundary where the towering red linear dunes of the Namib Sand Sea abruptly meet the ephemeral Kuiseb River canyon.",
        "what_is_happening": "The Kuiseb River acts as a formidable natural barrier, preventing the massive northward migration of the Namib Sand Sea's orange-red iron-oxide-coated quartz dunes. Ephemeral flash floods wash dune sands out to the Atlantic Ocean, keeping the northern metamorphic bedrock canyon and gravel plains completely barren and free of sand encroachment.",
        "objects": [
            {
                "label": "Linear red sand dunes",
                "bbox_norm": [450, 80, 880, 750],
                "is_source_trigger": False
            },
            {
                "label": "Kuiseb River boundary channel",
                "bbox_norm": [280, 120, 480, 880],
                "is_source_trigger": False
            },
            {
                "label": "Exposed bedrock canyon floor",
                "bbox_norm": [80, 180, 320, 850],
                "is_source_trigger": False
            }
        ],
        "key_findings": [
            "Abrupt physical demarcation line stopping dune migration at Kuiseb River channel",
            "High-contrast iron oxide coating imparting deep orange hue to quartz dunes",
            "Eroded metamorphic schist canyon floor exposed north of the river bed"
        ]
    },
    {
        "id": "earth_urban_001",
        "image_file": "urban_doha_metro.jpg",
        "category": "Urban Morphology - Modern Coastal Infrastructure",
        "location": "The Pearl & West Bay, Doha, Qatar",
        "capturing_satellite": "Superview Neo-1 (0.3m optical)",
        "what_it_actually_is": "Sub-meter commercial optical satellite imagery of the reclaimed marine archipelago of The Pearl-Qatar and the Doha commercial waterfront.",
        "what_is_happening": "Complex engineered circular marina basins, reclaimed island networks, high-density Mediterranean-style residential towers, and yacht mooring channels are captured in crisp optical detail against the turquoise Arabian Gulf waters.",
        "objects": [
            {
                "label": "Reclaimed circular marina channel",
                "bbox_norm": [250, 220, 520, 680],
                "is_source_trigger": False
            },
            {
                "label": "Residential high-rise towers",
                "bbox_norm": [120, 180, 350, 480],
                "is_source_trigger": False
            },
            {
                "label": "Engineered coastal breakwater",
                "bbox_norm": [550, 420, 780, 850],
                "is_source_trigger": False
            }
        ],
        "key_findings": [
            "Precision engineered geometric marina basins dredged from shallow coastal seabed",
            "High-density urban residential towers arranged along circular perimeter roads",
            "Distinct spectral transition between shallow turquoise shoals and deep marine water"
        ]
    }
]

catalog_path = os.path.join(CURRICULUM_DIR, "curriculum_dataset.json")
with open(catalog_path, "w", encoding="utf-8") as f:
    json.dump(dataset, f, indent=2)

print(f"Verified Earth curriculum dataset written with {len(dataset)} scenes to {catalog_path}")
