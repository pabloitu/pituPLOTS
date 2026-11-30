# Example data

The files here are reduced copies of the originals: clipped, resampled, summed
over magnitude bins or cut to the columns the examples use. Files that are not
listed below are released with the repository under its licence.

| File | Source | Licence |
|------|--------|---------|
| `faults.*` | Seebeck, H., Van Dissen, R., Litchfield, N., et al. (2023). New Zealand Community Fault Model, version 1.0: an improved geological foundation for seismic hazard modelling. New Zealand Journal of Geology and Geophysics. doi:10.1080/00288306.2023.2181362. Data: GNS Science, doi:10.21420/NMSX-WP67, © GNS Science. Only the `Name` and `SR_pref` fields are kept. | CC BY 4.0 |
| `events_dateline.csv` | New Zealand catalogue with standardised magnitudes: Christophersen, A., Bourguignon, S., Rhoades, D.A., Allen, T.I., Salichon, J., Ristau, J., Rollins, C., Gerstenberger, M.C. (2022). Consistent magnitudes over time for the revision of the New Zealand National Seismic Hazard Model. GNS Science report. doi:10.21420/A2SN-XM76. Christophersen, A., et al. (2024). Standardizing earthquake magnitudes for the 2022 revision of the Aotearoa New Zealand National Seismic Hazard Model. Bulletin of the Seismological Society of America. | Cited as required by the authors |
| `rates_a.csv.gz`, `rates_b.csv.gz`, `rates_c.csv.gz` | Woessner, J., Danciu, L., Giardini, D., et al. (2015). The 2013 European Seismic Hazard Model (ESHM13). Bulletin of Earthquake Engineering 13, 3553-3596. doi:10.1007/s10518-015-9795-1. Distributed by EFEHR. | Cited as required by EFEHR |
| `forecast_low_b.hdf5`, `forecast_high_b.hdf5` | Danciu, L., Nandan, S., Reyes, C., et al. (2021). The 2020 update of the European Seismic Hazard Model (ESHM20). EFEHR Technical Report 001. doi:10.3929/ethz-b-000590386 | Cited as required by EFEHR |
| `events_test.json` | Grünthal, G. and Wahlström, R. (2012). The European-Mediterranean Earthquake Catalogue (EMEC) for the last millennium. Journal of Seismology 16, 535-570. doi:10.1007/s10950-012-9302-y. Data: GFZ Data Services, doi:10.5880/GFZ.EMEC.001 (CC BY 4.0). Ekström, G., Nettles, M. and Dziewoński, A.M. (2012). The global CMT project 2004-2010. Physics of the Earth and Planetary Interiors 200-201, 1-9. doi:10.1016/j.pepi.2012.04.002 | Cited as required by the providers |
| `forecast_a.hdf5` to `forecast_d.hdf5` | 10-year forecasts of the CSEP-Italy experiment (Schorlemmer, D., et al. (2010). Setting up an earthquake forecast experiment in Italy. Annals of Geophysics 53(3). doi:10.4401/ag-4844): ALM.IT (Schorlemmer and Wiemer), LTST (Console, Murru and Falcone), HRSS (Werner), MPS04 (Meletti) | Cited as required by the authors |
| `events_forecast.json` | ISIDe Working Group (2007). Italian Seismological Instrumental and Parametric Database (ISIDe). Istituto Nazionale di Geofisica e Vulcanologia (INGV). doi:10.13127/ISIDE | Cited as required by INGV |
| `forecast_global.hdf5` | Bird, P., Jackson, D.D., Kagan, Y.Y., Kreemer, C. and Stein, R.S. (2015). GEAR1: a Global Earthquake Activity Rate model. Bulletin of the Seismological Society of America 105(5), 2538-2554. doi:10.1785/0120150058. As distributed with pyCSEP. | BSD 3-Clause (pyCSEP) |
| `region_nodes.dat` | New Zealand testing region, as distributed with pyCSEP | BSD 3-Clause |
| `slab_dep_grid.xyz.gz`, `slab_thk_grid.xyz.gz` | Hayes, G.P., Moore, G.L., Portner, D.E., Hearne, M., Flamme, H., Furtney, M. and Smoczyk, G.M. (2018). Slab2, a comprehensive subduction zone geometry model. Science 362, 58-61. doi:10.1126/science.aat4723. Data: U.S. Geological Survey, doi:10.5066/F7PV6JNV | Public domain |
| `trench.*` | Western edge of Slab2 (as above) | Public domain |
| `basemap_gray.tif` | Rendered from GEBCO Compilation Group (2025) GEBCO 2025 Grid (doi:10.5285/37c52e96-24ea-67ce-e063-7086abc05f29) | Public domain |
| `mechanisms.csv.gz` | Focal mechanisms and moment tensors mostly from the Global CMT catalogue (Ekström, G., Nettles, M. and Dziewoński, A.M. (2012), as above), with some from the USGS ComCat catalogue and the ISC-GEM catalogue; positions, depths and magnitudes are the author's own compilation | Cited as required by the providers |
