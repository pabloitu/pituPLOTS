API
===

Containers
----------

.. autoclass:: pituplots.Catalog
   :special-members: __getitem__
.. autoclass:: pituplots.Grid
   :members: from_points, contains
.. autoclass:: pituplots.Sites
.. autoclass:: pituplots.Profile

Maps and basemaps
-----------------

.. autofunction:: pituplots.make_map
.. autofunction:: pituplots.extent_from
.. autofunction:: pituplots.unwrap_lon
.. autofunction:: pituplots.add_gridlines
.. autofunction:: pituplots.get_basemap
.. autofunction:: pituplots.add_basemap
.. autofunction:: pituplots.register_basemap

Catalogs, grids and vectors
---------------------------

.. autofunction:: pituplots.plot_catalog
.. autofunction:: pituplots.magnitude_sizer
.. autofunction:: pituplots.add_magnitude_key
.. autofunction:: pituplots.size_by_value
.. autofunction:: pituplots.highlight
.. autofunction:: pituplots.plot_grid
.. autofunction:: pituplots.plot_field
.. autofunction:: pituplots.plot_sites
.. autofunction:: pituplots.plot_region
.. autofunction:: pituplots.plot_points
.. autofunction:: pituplots.plot_lines
.. autofunction:: pituplots.plot_polygons
.. autofunction:: pituplots.plot_sources

Sections
--------

.. autofunction:: pituplots.make_profile
.. autofunction:: pituplots.profiles_from_line
.. autofunction:: pituplots.project
.. autofunction:: pituplots.plot_section
.. autofunction:: pituplots.add_slab
.. autofunction:: pituplots.add_profile_map

Elements and multi-panel figures
--------------------------------

.. autofunction:: pituplots.add_colorbar
.. autofunction:: pituplots.add_size_legend
.. autofunction:: pituplots.add_locator
.. autofunction:: pituplots.add_scalebar
.. autofunction:: pituplots.add_labels
.. autofunction:: pituplots.add_panel_label
.. autofunction:: pituplots.add_class_legend
.. autofunction:: pituplots.panels
.. autofunction:: pituplots.strip_panels
.. autofunction:: pituplots.compare_grids

Statistics
----------

.. autofunction:: pituplots.stats.plot_fmd
.. autofunction:: pituplots.stats.b_value
.. autofunction:: pituplots.stats.mc_maxc
.. autofunction:: pituplots.stats.plot_b_stability
.. autofunction:: pituplots.stats.plot_magnitude_time
.. autofunction:: pituplots.stats.plot_cumulative
.. autofunction:: pituplots.stats.plot_curves
.. autofunction:: pituplots.stats.plot_uhs
.. autofunction:: pituplots.stats.plot_kaverina
.. autofunction:: pituplots.stats.plot_density
.. autofunction:: pituplots.stats.plot_joint
.. autofunction:: pituplots.stats.plot_coverage
.. autofunction:: pituplots.stats.plot_residuals
.. autofunction:: pituplots.stats.plot_residual_hist
.. autofunction:: pituplots.stats.binned
.. autofunction:: pituplots.stats.plot_disagg_mr
.. autofunction:: pituplots.stats.plot_disagg_eps
.. autofunction:: pituplots.stats.plot_disagg_trt
.. autofunction:: pituplots.stats.weichert
.. autofunction:: pituplots.stats.gr_model
.. autofunction:: pituplots.stats.plot_mfd

Focal mechanisms
----------------

.. autofunction:: pituplots.plot_mechanisms
.. autofunction:: pituplots.mechanisms.beach_path
.. autofunction:: pituplots.stats.mech.mechanisms
.. autofunction:: pituplots.stats.mech.plunges
.. autofunction:: pituplots.stats.mech.plunges_of
.. autofunction:: pituplots.stats.mech.auxiliary
.. autofunction:: pituplots.stats.mech.from_tensor
.. autofunction:: pituplots.stats.mech.fmc_class
.. autofunction:: pituplots.stats.mech.kagan
.. autofunction:: pituplots.stats.mech.representative
.. autofunction:: pituplots.stats.mech.kaverina
.. autofunction:: pituplots.stats.mech.frohlich

3D scenes
---------

Needs ``pip install "pituplots[3d]"``. Call ``plotter.show()`` to open the window.

.. autofunction:: pituplots.scene.plot_catalog_3d
.. autofunction:: pituplots.scene.screenshot
.. autofunction:: pituplots.scene.export_flags
.. autofunction:: pituplots.scene.show_events
.. autofunction:: pituplots.scene.window
.. autofunction:: pituplots.scene.animate
.. autofunction:: pituplots.scene.fade
.. autofunction:: pituplots.scene.add_section
.. autofunction:: pituplots.scene.remove_section
.. autofunction:: pituplots.scene.view_section
.. autofunction:: pituplots.scene.facing
.. autofunction:: pituplots.scene.step_section
.. autofunction:: pituplots.scene.clip_layers
.. autofunction:: pituplots.scene.on_wheel
.. autofunction:: pituplots.scene.subset
.. autofunction:: pituplots.scene.add_graticule
.. autofunction:: pituplots.scene.add_axes
.. autofunction:: pituplots.scene.set_look
.. autofunction:: pituplots.scene.inset
.. autofunction:: pituplots.scene.to_lonlat
.. autofunction:: pituplots.scene.degrees
.. autofunction:: pituplots.scene.full_bounds
.. autofunction:: pituplots.scene.make_frame
.. autofunction:: pituplots.scene.to_scene

3D layers
---------

Layers in any CRS line up with the catalog through the scene frame. A config's ``layers`` list adds them in
one call, and the app shows each with a visibility box and an opacity slider.

.. autofunction:: pituplots.layers.add_dem
.. autofunction:: pituplots.layers.add_surface
.. autofunction:: pituplots.layers.add_shapes
.. autofunction:: pituplots.layers.add_mesh
.. autofunction:: pituplots.layers.add_layers
.. autofunction:: pituplots.layers.drape
.. autoclass:: pituplots.scene.Picker
   :members: at, fields, toggle, table, export

App
---

Needs ``pip install "pituplots[app]"``. From a shell: ``pituplots-3d catalog.csv --config catalog.yaml``.

.. autofunction:: pituplots.app.build_app
.. autofunction:: pituplots.app.main
.. autofunction:: pituplots.app.columns
.. autofunction:: pituplots.scene.radius

Style
-----

.. autofunction:: pituplots.use_theme
.. autofunction:: pituplots.theme
.. autofunction:: pituplots.style.themes.load_theme
.. autofunction:: pituplots.darkgrid
.. autofunction:: pituplots.alpha_cmap
.. autofunction:: pituplots.discrete_cmap
.. autofunction:: pituplots.muted
.. autofunction:: pituplots.class_breaks

Palettes
--------

Colormaps registered as ``pitu.<name>`` (and ``_r``), tested on rasters over a basemap, catalog points, bars
and lines, under normal vision and simulated colour-vision deficiency. Sequential and point maps run light to
dark. ``source(name)`` gives the reference to cite.

=============  ==========================================================================================
sequential     devon, oslo, ice, hcl_glacier, hcl_moss, hcl_warm, acton, hcl_dusk, tide, loam (and
               matplotlib magma)
points         lipari, thermal, hawaii, pt_coral, pt_forest, pt_sea; use with ``depth_classes``
diverging      balance, sunset, hcl_div, hcl_div_muted, hcl_teal_orange (and matplotlib coolwarm)
rainbow        tol_rainbow, roma, batlow, hcl_spectral
categorical    petroff10, tol_muted (on a basemap); okabe, harbor, vivid, earth (colour-blind safe, used
               by the v0.3 themes); dark2, set2, tableau10, glasbey_dark, hcl_calm (bars and lines on white;
               only hcl_calm is colour-blind safe, pair the others with dashes)
=============  ==========================================================================================

.. autofunction:: pituplots.palette
.. autofunction:: pituplots.palettes
.. autofunction:: pituplots.colormaps
.. autofunction:: pituplots.depth_classes
.. autofunction:: pituplots.depth_color
.. autofunction:: pituplots.style.palettes.cvd_distance
.. autofunction:: pituplots.centre_alpha
.. autofunction:: pituplots.style.palettes.source

Readers
-------

.. autofunction:: pituplots.io.read_catalog
.. autofunction:: pituplots.io.load_config
.. autofunction:: pituplots.io.trim_catalog
.. autofunction:: pituplots.io.read_csep_grid
.. autofunction:: pituplots.io.read_csep_nodes
.. autofunction:: pituplots.io.read_rate_csv
.. autofunction:: pituplots.io.read_geotiff
.. autofunction:: pituplots.io.read_slab2
.. autofunction:: pituplots.io.read_vector
.. autofunction:: pituplots.io.cells_to_outline
.. autofunction:: pituplots.io.read_datastore
.. autoclass:: pituplots.io.oq.OQResults
   :members: curves, mean, quantile, maps, to_window, check, branches
.. autofunction:: pituplots.io.read_disagg
.. autoclass:: pituplots.io.Disagg
   :members: index, pct, means, return_periods
.. autofunction:: pituplots.io.read_csv
.. autofunction:: pituplots.io.read_sources

pyCSEP
------

.. autofunction:: pituplots.adapters.csep.from_csep_catalog
.. autofunction:: pituplots.adapters.csep.from_csep_region
.. autofunction:: pituplots.adapters.csep.from_csep_forecast
.. autofunction:: pituplots.adapters.csep.to_csep_catalog
.. autofunction:: pituplots.adapters.csep.to_csep_forecast

Slides
------

.. autofunction:: pituplots.slides.new
.. autofunction:: pituplots.slides.update_theme

Errors
------

.. autoclass:: pituplots.MissingDependency
.. autoclass:: pituplots.ConsistencyError
.. autoclass:: pituplots.PituplotsWarning
