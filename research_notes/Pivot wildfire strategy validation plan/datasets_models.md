# Open datasets and ML models for a wildfire-evacuation strategy system (India Phase 1)

Method note: ~15 tool calls (searches plus one direct fetch of the FIRMS API doc). Items marked "UNVERIFIED" come from background knowledge, not a page I read this session. They are listed under Gaps/Inferences with canonical URLs to check, not as cited facts. Today is 2026-10-15.

## 1. Fire occurrence, hotspots, burned area, perimeters

### Takeaway
NASA FIRMS (free MAP_KEY API) is the practical backbone for India hotspots. FSI's alert system is built on the same MODIS/VIIRS detections but has no confirmed public bulk download. Global Fire Atlas (2003-2016, from MCD64A1) gives fire-level spread speed/direction for calibration. US data (FPA-FOD, WFIGS) and the NIST Camp Fire datasets are the best sources for calibration events.

### Cited Findings
- FIRMS Area API URL pattern: `/api/area/csv/[MAP_KEY]/[SOURCE]/[west,south,east,north]/[DAY_RANGE]/[DATE]`. Sources include MODIS_NRT/MODIS_SP, VIIRS_SNPP_NRT/SP, VIIRS_NOAA20_NRT/SP, VIIRS_NOAA21_NRT, LANDSAT_NRT (US/Canada only). DAY_RANGE is 1-5 days per query, so multi-year pulls need looping. Free MAP_KEY required. Limit is 5,000 transactions per 10 minutes. Use SP (standard processing) for historical, NRT for live. — [FIRMS API](https://firms.modaps.eosdis.nasa.gov/api/area/)
- FSI alerts: hotspots from MODIS (Aqua/Terra) and SNPP-VIIRS are processed at NRSC Hyderabad. FSI sends SMS, plus KML/CSV by email, to State Forest Departments. Only hotspots inside a forest mask are sent. ~299,574 registered SMS users; alert frequency follows satellite passes (~6 per day). — [FSI Forest Fire](https://fsiforestfire.gov.in), [FSI technical note](https://fsiforestfire.gov.in/libraries/assets/documents/technical-information-series-v1-n2.pdf), [FSI FAQ](https://fsiforestfire.gov.in/document/faq.pdf)
- Global Fire Atlas (Andela et al., ESSD 11, 529-552, 2019): 2003-2016, 13.3 million individual fires >=21 ha, from MODIS C6 MCD64A1 (500 m). Gives ignition time/location, size, duration, daily expansion, spread speed and direction. Gridded 500 m layers, shapefiles of perimeters/ignitions, and a 0.25-degree monthly aggregate. DOI 10.3334/ORNLDAAC/1642, hosted at ORNL DAAC. — [ESSD paper](https://essd.copernicus.org/articles/11/529/2019/), [ORNL user guide](https://data.ornldaac.earthdata.nasa.gov/public/cms/CMS_Global_Fire_Atlas/comp/CMS_Global_Fire_Atlas.pdf). Download liveness not checked.
- Uttarakhand context: MODIS 2001-2020 analysis finds Uttarakhand the most fire-prone NW Himalayan state, with May the highest fire count. An ARIES study using MODIS/VIIRS/ERA5 reports a June peak and more intense, larger fires in Kumaon than Garhwal. The two studies disagree on the peak month. — [Nat. Hazards 2022 (IDEAS)](https://ideas.repec.org/a/spr/nathaz/v114y2022i3d10.1007_s11069-022-05530-5.html), [ARIES](https://www.aries.res.in/node/1838)
- Satellite fire-detection accuracy in Uttarakhand is modest. A 2025 15-year MODIS C6 study reports 62.3% overall accuracy (KHAT 0.59). A 2023 ISPRS paper reports 66.25% for Landsat-8 burnt-area mapping in the 2022 season. — [ISPRS 2023](https://isprs-archives.copernicus.org/articles/XLVIII-M-3-2023/285/2023/)
- FPA-FOD: the Forest Service Research Data Archive licence is set per publication (the archive index entry is CC BY 4.0). The FPA-FOD record itself was not found. — [FS RDA data use](https://www.fs.usda.gov/rds/archive/dataUseInfo)

### Inferences
- Phase 1 pipeline: FIRMS VIIRS 375 m (SNPP+NOAA20) for the hotspot layer. Global Fire Atlas perimeters to extract speed/direction distributions for Indian fires 2003-2016, as simulator calibration targets (Rate of Spread priors).
- Because FSI sends only forest-masked hotspots by SMS/email, use raw FIRMS and apply your own forest mask (ESA WorldCover/Bhuvan LULC). Optionally request FSI's CSV feed formally via a faculty letter.
- Hotspot-detection accuracy of about 62-66% for Himalayan fires means treat hotspots as probabilistic, not ground truth, in evaluation.

### Gaps (UNVERIFIED; canonical URLs to check)
- MCD64A1 (500 m monthly burned area; LP DAAC https://lpdaac.usgs.gov/products/mcd64a1v061/), EFFIS (https://effis.jrc.ec.europa.eu), Canadian National Fire Database (https://cwfis.cfs.nrcan.gc.ca/ha/nfdb), NIFC/WFIGS perimeters (https://data-nifc.opendata.arcgis.com), GeoMAC (retired, superseded by WFIGS), FPA-FOD landing (https://www.fs.usda.gov/rds/archive/catalog/RDS-2013-0009.6): not fetched; licences and current versions unconfirmed. Sentinel-2/Landsat burned-area (dNBR via Google Earth Engine or Copernicus Data Space) also unfetched.
- No public bulk download of FSI alert history confirmed; the FSI NRT page appeared to require login.

## 2. Weather, fuel, terrain, land cover

### Takeaway
ERA5 (0.25 deg, about 31 km) and ERA5-Land (about 9 km, 0.1 deg) via the new CDS are the main weather sources. Terrain and land-cover sources and Bhuvan are mostly unverified here, and Bhuvan access is restrictive (registration, tile caps, MOU for LULC).

### Cited Findings
- ERA5: ~31 km (0.25 deg grid), 137 levels. ERA5-Land: ~9 km (0.1 deg hourly). Use the Copernicus Climate Data Store with an ECMWF account, accepted dataset licence, and a personal access token. Older `/api/v2` tutorials are outdated. — [ECMWF Confluence ERA5 family](https://confluence.ecmwf.int/spaces/CKB/pages/181127817/The+family+of+ERA5+datasets), [ERA5-Land time series forum post](https://forum.ecmwf.int/t/new-dataset-published-in-cds-era5-land-hourly-time-series-data-from-1950-to-present/13293)
- Bhuvan/NOEDA: older policy gives a single-user, non-transferable licence, allows derived value-added products, excludes internet hosting. Download cap of 20 tiles/day for Cartosat-1 DEM. LULC 1:250k via clip-and-ship needs an MOU stating the purpose. Policy wording is from 2012-2015 sources and may have changed. — [OSM wiki on Indian govt geodata](https://wiki.openstreetmap.org/wiki/Open_Geospatial_Data_from_Government_of_India), [Talk-in 2015](https://lists.openstreetmap.org/pipermail/talk-in/2015-May/002279.html)

### Inferences
- Code path: `cdsapi` for ERA5-Land (T2m, dewpoint, u10/v10, precip, soil moisture) to compute RH, wind, and FWI-style inputs. Do not host Bhuvan-derived products publicly (hosting exclusion). Prefer ESA WorldCover and Copernicus DEM as the open, redistributable base.

### Gaps (UNVERIFIED)
- IMD gridded data (https://imdpune.gov.in/lrfindex.php, rainfall 0.25 deg, temperature 1 deg), NASA POWER (https://power.larc.nasa.gov/docs/services/api/), SRTM/Copernicus DEM GLO-30 (https://dataspace.copernicus.eu), ESA WorldCover 10 m (https://esa-worldcover.org), LANDFIRE (US only, no India coverage), Copernicus Global Land Cover, GFED/CEMS FWI (Copernicus Emergency Management Service fire-weather reanalysis). Resolutions and licences from memory only. India has no LANDFIRE-equivalent fuel-model map; fuel models must be derived (WorldCover/forest type to Anderson/Scott-Burgan crosswalk), a known gap.

## 3. Exposure and infrastructure

### Takeaway
WorldPop and GHSL give open 100 m population grids with CC BY 4.0 evidence. OSM via osmnx is the road/shelter/hospital base (unfetched, but standard). India's gridded population accuracy is a documented concern.

### Cited Findings
- WorldPop India 100 m constrained 2020 population is a GeoTIFF (people per cell); WorldPop data are stated as CC BY 4.0 (evidence from the sibling 1 km product page and Earth Engine catalog). — [WorldPop India 100 m](https://hub.worldpop.org/geodata/summary?id=49804), [GEE WorldPop](https://developers.google.com/earth-engine/datasets/catalog/WorldPop_GP_100m_pop)
- GHS-POP R2023A: 100 m, 1975-2030, JRC; mirrored as CC-BY-4.0. — [GEE GHS-POP](https://developers.google.com/earth-engine/datasets/catalog/JRC_GHSL_P2023A_GHS_POP), [EU Africa Knowledge Platform](https://africa-knowledge-platform.ec.europa.eu/node/37022)
- A 2024 IIHS study benchmarks WorldPop and GHS-POP against Indian census town/village counts (findings not retrieved). — [IIHS](https://iihs.co.in/knowledge-gateway/?p=21464)

### Inferences
- Use both WorldPop and GHS-POP and report the spread as population uncertainty. Mountain hamlets and seasonal pilgrim/tourist loads are likely undercounted; Census India village-level tables are needed for validation.

### Gaps (UNVERIFIED)
- OSM/osmnx (https://osmnx.readthedocs.io, ODbL licence), Healthsites.io (https://healthsites.io), NDMA shelter data (no open dataset found), Census 2011 village directory (https://censusindia.gov.in): not fetched. Road attributes in Uttarakhand OSM (width, one-way, surface, seasonal closures) are likely incomplete; expect to ground-truth.

## 4. Historical evacuation and event data

### Takeaway
The best open evacuation data are US: NIST's Camp Fire NETTRA database, Kincade Fire GPS routes, Glass Fire detector data, and Maui FHWA counts. Nothing open was found for Mati, Uttarakhand 2016/2021, or Black Summer. Indian evacuation timing data is effectively absent.

### Cited Findings
- NIST TN 2252 (Camp Fire NETTRA): notification, evacuation, traffic, temporary refuge, rescues, fatalities. Over 2,600 observations integrated into a spatiotemporal database. Based on NIST TN 2135 fire progression timeline. A data.gov entry exists (NIST contact Eric Link); raw file access not confirmed. — [NIST TN 2252](https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2252.pdf), [supplement](https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2252sup.pdf), [NIST page](https://www.nist.gov/publications/case-study-camp-fire-notification-evacuation-traffic-and-temporary-refuge-areas-nettra)
- BCAG post-Camp Fire study reports traffic count changes (Paradise/Magalia volume -43%). — [BCAG](https://www.bcag.org/documents/Camp%20Fire/Post-Camp-Fire-Study-Appendix-A.pdf)
- Kincade Fire (2019) highway vehicle routing dataset from GPS trajectories, 21,160 records, Sonoma County, in Scientific Data (doi 10.1038/s41597-022-01731-6). — [Springer Nature community post](https://communities.springernature.com/posts/saving-lives-in-wildfire-disasters-with-gps-data)
- Glass Fire (2020) traffic dataset from vehicle detector stations is openly available. Maui 2023: FHWA traffic monitoring counts and FSRI Lahaina timeline report. — [FSRI Lahaina](https://fsri.org/research-update/lahaina-fire-comprehensive-timeline-report-released-attorney-general-hawaii), [Maui traffic study](https://www.citedrive.com/en/discovery/roadway-traffic-assessment-of-the-2023-maui-wildfires/)

### Inferences
- Calibrate evacuation-simulator behaviour (departure-time distributions, capacity loss in smoke) on Camp Fire and Kincade, then test transfer to a Himalayan single-road village scenario as a stress test, not as validated prediction.
- For Uttarakhand 2016/2021 use news/NDMA/SDMA reports and casualty counts only as qualitative scenario seeds.

### Gaps
- No open data found for Mati 2018, Uttarakhand 2016/2021 evacuations, or Australia Black Summer evacuation timing; casualty figures not retrieved. Camp Fire traffic raw-file location unconfirmed.

## 5. ML datasets/models for "classification as tools"

### Takeaway
Public benchmarks are US-centric; expect modest skill and poor India transfer. Wrap models as tools returning a probability plus a calibration and applicability flag.

### Cited Findings
- Next Day Wildfire Spread (Huot et al.): 1 km multivariate US data, ~a decade, IEEE TGRS 2022; original Kaggle path fantineh/next-day-wildfire-spread; Kaggle licence not confirmed. — [arXiv 2112.02447](https://arxiv.org/pdf/2112.02447)
- WildfireSpreadTS (NeurIPS 2023 D&B): 13,607 images, 607 US fire events, Jan 2018-Oct 2021, ~48.4 GB on Zenodo; licence not confirmed in snippet. — [Zenodo](https://zenodo.org/records/8006177), [NeurIPS paper](https://papers.neurips.cc/paper_files/paper/2023/file/ebd545176bdaa9cd5d45954947bd74b7-Paper-Datasets_and_Benchmarks.pdf)
- FireRisk: 91,872 NAIP images, 7 classes, labels from USDA WHP; best accuracy 65.29% (MAE, ImageNet1k pretraining). GitHub CharmonyShen/FireRisk. — [arXiv 2303.07035](https://arxiv.org/pdf/2303.07035)
- FASDD: >120,000 images (ground/UAV/satellite); mAP 84.9/89.7/74.0% on the three subsets with Swin Transformer models. — [GSIS 2025](https://doaj.org/article/203ed506cdc94ae49fd0c31715bbefa0), [ESSD preprint](https://essd.copernicus.org/preprints/essd-2022-394/)
- FLAME (Arizona pile-burn drone): 39,375 train and 8,617 test frames for fire classification. D-Fire: >21,000 images (14,692 fire and 11,865 smoke boxes, YOLO format) per a secondary source only. — [FLAME](https://experts.nau.edu/en/datasets/the-flame-dataset-aerial-imagery-pile-burn-detection-using-drones-2/), [arXiv 2403.03463](https://arxiv.org/pdf/2403.03463)
- Additional spread benchmarks: TS-SatFire, BCWildfire, WildfireSpreadBench. — [TS-SatFire](https://arxiv.org/pdf/2412.11555), [BCWildfire](https://arxiv.org/pdf/2511.17597), [WildfireSpreadBench](https://arxiv.org/pdf/2609.22191) (the last cited only from a search listing; not read)

### Inferences
- FireRisk's 65% on 7 classes and weak India transfer imply tool outputs should be coarse (e.g. low/medium/high) with abstention. Spread models trained on US data will be miscalibrated for Himalayan pine/oak terrain; evaluate on Indian Global Fire Atlas events before use.
- Tool wrapper design (recommended, not sourced): each tool returns {label, probability, calibrated_confidence, in_distribution flag, input provenance}; calibrate with temperature scaling or isotonic regression on a held-out Indian/regional set; report ECE and Brier score; agent must refuse or flag when the flag is false. For spread tools, emit ensembles of burned-area masks rather than a single mask.

### Gaps (UNVERIFIED)
- CEMS/FWI risk classifiers, ignition prediction, burned-area segmentation, and road-blockage/flood detection: no specific dataset verified. Accuracy for India-region models not found. Licences for NDWS, WildfireSpreadTS, D-Fire not confirmed.

## 6. Minimal 7-week data starter kit

### Takeaway
Concentrate on a few reliable, free, API-accessible sources: FIRMS, ERA5-Land, Global Fire Atlas, WorldPop/GHSL, OSM, Copernicus DEM/WorldCover, plus NIST Camp Fire and Kincade for evacuation behaviour.

### Cited Findings
- FIRMS needs a MAP_KEY; 5-day window per call; 5,000 tx/10 min. — [FIRMS API](https://firms.modaps.eosdis.nasa.gov/api/area/)
- CDS access needs an ECMWF account, accepted licence, and personal access token. — [ECMWF forum](https://forum.ecmwf.int/t/new-dataset-published-in-cds-era5-land-hourly-time-series-data-from-1950-to-present/13293)

### Inferences (recommended plan; library names from background knowledge)
- Wk1: accounts and keys (FIRMS, CDS, Earthdata, Zenodo); AOI bounding boxes for Uttarakhand (about 28.7-31.5N, 77.5-81.1E) and one Western Ghats site. Libraries: requests/pandas for FIRMS, `cdsapi`, `osmnx`, `geopandas`, `rasterio`, `rioxarray`, `xarray`, `earthaccess`.
- Wk2: FIRMS VIIRS history 2012-2025 (looped 5-day calls) and MODIS_SP; forest-mask filter; seasonal climatology.
- Wk3: ERA5-Land hourly for fire seasons (Feb-Jun); derive wind, RH, FWI inputs; DEM slope/aspect; WorldCover.
- Wk4: Global Fire Atlas Indian subset, with speed/direction distributions for calibration.
- Wk5: osmnx road graphs for 3-5 villages/towns; WorldPop + GHSL; hospitals and shelters from OSM; field-check against Google imagery.
- Wk6: Camp Fire (NIST TN 2252) and Kincade GPS data for behaviour calibration; NDWS/WildfireSpreadTS for a baseline spread tool.
- Wk7: data cards, licences log, calibration tests, freeze versions.

### Gaps
- Exact download paths for ORNL Global Fire Atlas, LP DAAC, and Copernicus DEM were not verified.

## 7. Licensing, ethics and India data gaps

### Takeaway
Most chosen sources are CC BY/open but Bhuvan has restrictive terms; India lacks open fuel maps, evacuation records, and shelter inventories.

### Cited Findings
- WorldPop and GHSL: CC BY 4.0 (see section 3). Bhuvan: single-user licence, no internet hosting, MOU for LULC (see section 2). FS Research Data Archive: licence per record, citation expected. — [FS RDA](https://www.fs.usda.gov/rds/archive/dataUseInfo)
- FSI alerts go to forest departments, not public bulk. — [FSI](https://fsiforestfire.gov.in)

### Inferences
- OSM is ODbL (share-alike on derived databases; UNVERIFIED here); ERA5 requires attribution. Keep a licence register per dataset.
- Ethics: evacuation GPS datasets are de-identified but still sensitive; do not attempt re-identification. Do not present simulator outputs as operational evacuation advice; keep disaster-authority (SDMA/NDMA) in the loop. Casualty and population undercounts in remote areas bias risk toward underserved communities.
- Data gaps in India: no open fuel-model map; no evacuation timing or traffic count data; weak shelter/hospital completeness; village-level population uncertainty; low hotspot accuracy.

### Gaps
- Current NRSC/NOEDA terms, IMD data-sharing terms, and OSM India completeness were not verified.
