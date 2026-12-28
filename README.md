# Vertical Datum Transformation in Taiwan

In Taiwan, TWVD2001 and LAT are the official vertical datum. TWVD2001  is derived from the tidal information of Keelung Tide Station from 1957 to 1991 under the standard atmosphere environment of January 1, 1990. TWCD2021 has been announced in 2021. The tide observation records from 33 long-term tide gauges of the complete 19-year astronomical tide cycle from 2003 to 2021 were modeled  by reconciling the tide observation records from 1993 to 2020. Lat is a part of TWCD2021, and there are other vertical daum(HAT, MSL and others) and transformation interval(e.g. SEP model).

The data includes as following:
1. Tide gauge 
2. Bench Marks
3. TaiWaN Tide model (The mean sea surface model was derived using satellite altimetry observation data from 1992 to 2019, the mean sea surface data from long-term tide stations, and the geoid model (TWHYGEO2014) published by the Ministry of the Interior. The interpolation was performed using the minimum curvature method with a spatial resolution of 30 seconds to obtain the mean sea surface model relative to the reference time of 2005.0. The mean sea surface model was then re-estimated relative to the reference time of 2012.0.)
If you want to know the detailed, please refer to MOI website.(https://www.land.moi.gov.tw/upload/d5-202204151442005.pdf)


![image](datum_relationship.png)
                                
                               The relationship between all vertical datum


# Version 3.0

## Install and run
```
pip install -r requirements.txt
python depth_trans_ver.py            # window
python depth_trans_ver.py --help     # command line
```

## Command line
```
# one point: 20 m below MSS, expressed as depth below LAT
python depth_trans_ver.py point --from MSS --to LAT 119.9 23.6 20

# TWD97 TM2 text file; columns by number or by header name
python depth_trans_ver.py file --from EL --to LAT --crs EPSG:3826 --columns E,N,h survey.csv -o survey_LAT.csv

# GeoTIFF / BAG / LAS / LAZ use the coordinate system stored in the file
python depth_trans_ver.py file --from EL --to GEOID --out-type height dem.tif -o dem_geoid.tif

# BAG (single or variable resolution); values are heights, so no --in-type is needed
python depth_trans_ver.py file --from EL --to LAT survey.bag -o survey_LAT.bag
python depth_trans_ver.py file --from EL --to LAT survey.bag -o survey_LAT.tif

# whole folders, with sub-folders; writes batch_summary.csv
python depth_trans_ver.py batch --from EL --to LAT --crs EPSG:3826 -r survey_folder -o converted

# separation model between any two surfaces, as GeoTIFF
python depth_trans_ver.py sep --from EL --to LAT -o SEP_LAT.tif
```
Surfaces: MSS HAT MHWS MHW MHWN MLWN MLW MLWS ISLW LAT GEOID EL

## Batch mode
One set of options is used for all files; kinds can be mixed. A failed file does not stop the others.
Files whose output already exists are skipped, so a stopped run can be continued. After changing any
option, add `--overwrite` or use a new output folder. `--dry-run` only lists the files.
The exit code is 1 when a file failed.

## Windows program (no Python needed)
Run `build_exe.bat` on Windows, or the "Build Windows EXE" workflow on GitHub and download its artifact.
Keep the whole `VerticalDatum` folder together:
- `VerticalDatum.exe`: the window
- `vdatum.exe`: the command line, for example `vdatum batch --from EL --to LAT in -o out`

## Values and signs
- `depth`: below the surface, down positive. `height`: above the surface, up positive.
- `EL` (ellipsoid) is always a height. Every other surface defaults to depth.
- H is the ellipsoidal height of a surface: height_out = height_in - (H_out - H_in).

## Quality flag
| flag | meaning |
|---|---|
| 0 | bilinear interpolation from four grid nodes |
| 1 | coastline cell, only 1-3 valid nodes |
| 2 | extrapolated from the nearest node (within `--max-extrap-km`, default 2) |
| 9 | no model value; the result is NaN (nodata in GeoTIFF and BAG; the point is dropped in LAS/LAZ) |

Each output also gets a `.report.json` with the model, surfaces, signs, formula and flag counts.

## Model data
`vertical_datum/data/twcd2021.npz` is built from the MOI 30-arcsecond files:
```
python depth_trans_ver.py build <folder with MSS.xyz, MSS_H.xyz, HAT.xyz ... LAT.xyz>
```
In the MOI files only MSS and SEP are ellipsoidal heights; the tidal surfaces are relative to MSS.
The build step adds MSS to them and checks that SEP = MSS + LAT. The geoid is MSS - MSS_H, so it
covers the sea only; pass `--geoid file.xyz` (ellipsoidal heights, same grid) to cover land too.

## BAG files
The file is copied and only elevations change: `elevation`, VR refinements, tracking lists,
`nominal_elevation` and `shoal_elevation`. Uncertainty is kept (the model's own uncertainty is not
added). The vertical datum in the metadata is updated and the conversion is added to its lineage. VR files written to GeoTIFF are resampled.

If the file does not state its vertical datum, or it differs from the input surface, the window asks
before converting. The command line asks too; in scripts it skips the file unless you add `--yes`.
MSL is not treated as MSS.

## Tests
```
python -m pytest
```

## Data source
Department of Land Administration, Ministry of the Interior, Taiwan: depth datum and depth system
data (TWCD2021, 30 arc-second grids). <https://data.gov.tw/dataset/152226>

`vertical_datum/data/twcd2021.npz` is derived from this data: MSS was added to the tidal surfaces to
give ellipsoidal heights, and the geoid was computed as MSS − MSS_H. The data is made available to the
public under the Open Government Data License, version 1.0; users may use it in compliance with the
terms of that license: <https://data.gov.tw/license>

## License
Copyright (C) 2025-2026 Ming-Yi Hsu

The program is licensed under the GNU General Public License, version 3 (GPL-3.0-only); see
[LICENSE](LICENSE). It comes with no warranty. The datum model and its source data are not covered by
the GPL; they stay under the Open Government Data License described above.
