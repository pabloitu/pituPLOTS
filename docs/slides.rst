Slides
======

House style for beamer talks: the ``pitu`` theme, layouts for different audiences, and the rules and lessons collected from past decks.

Setup
-----

.. code:: bash

   pituplots-slides new talks/2612_vega --palette harbor --title "Simulating with VEGA"
   pituplots-slides new /tmp/demo --demo --build     # every layout, rendered to demo.pdf
   pituplots-slides update talks/2612_vega           # refresh the theme file in an old deck

The same from Python: ``pituplots.slides.new(folder, palette=..., demo=True)``. The folder gets ``pres.tex``, ``beamerthemepitu.sty``, ``NOTES.md``, ``figures/`` and ``figs/``. The preamble that ``pres.tex`` starts from:

.. code:: latex

   \documentclass[9pt,ignorenonframetext,aspectratio=169,xcolor=dvipsnames]{beamer}
   \usetheme[palette=cambridge]{pitu}   % cambridge | harbor | vivid | earth | okabe
   \graphicspath{{./figures/}}

-  pdfLaTeX through ``latexmk -pdf``. Computer Modern / Latin Modern text, serif only in maths.
-  The deck folder holds ``pres.tex``, ``figures/`` (outputs), ``figs/`` (scripts that make them), ``NOTES.md`` and ``OUTLINE.md``.
-  ``cambridge`` reproduces the current look. The other palettes change only the colours: same layout, same macros.

Writing
-------

-  Don't explain basics to an expert audience. GR, b-value, Mc, Slab2, declustering and tornado plots need no definition.
-  Every bullet carries a fact, a number, a decision or a question. Delete bullets that only announce, summarise or motivate ("we show", "this highlights", "key", "robust", "comprehensive", "importantly", "in order to",
   "it is worth noting"). No closing summary bullets on figure slides.
-  At most 4 bullets per slide, normally under 12 words each. Telegraphic style is fine.
-  Short slide titles, one to three words, on scientific decks. On a talk meant to persuade, use a full-sentence claim instead (see Audiences).
-  Questions for the audience go in ``\begin{question}...\end{question}``, one or two lines at the bottom of the slide.
-  Facts still to verify go in ``\note{}``, never on the slide.
-  Every number on a slide comes from a file or a script you ran. Record the source per slide in ``NOTES.md``.

Layout and figures
------------------

-  Every frame is ``[t]``. Figures dominate: on a figure slide the figure takes at least 60 % of the area.
-  Readable means: rasterise the page at 100 dpi and the axis labels are legible. If not, crop, pick another figure, or regenerate it at slide size. A figure that was fine in a paper is usually illegible at 5 cm wide.
-  Set figure heights in cm: 6.4–7.0 cm for the main figure, 5.6–5.9 cm when a question or takeaway sits below it, 4.3–4.4 cm when bullets sit underneath. Use ``width=\textwidth,height=Xcm,keepaspectratio``.
-  Prefer ``columns`` or one centred figure over ``textpos``. Columns are ``[T,onlytextwidth]`` with widths summing to about 0.98. Push a text column down with ``\vspace{3--6mm}`` to line it up with the plot area.
-  Comparable slides use the same figure heights and alignment (for example, all source-model slides: text left 35 %, figures right).
-  Captions go in ``\foot{}`` (tiny grey text at the bottom), not in ``caption``.
-  Nothing may overlap the title bar, the text or the footer. ``\foot`` sits at 8.45 cm, ``question`` at 7.6 cm and ``takeaway`` at 7.45 cm. The question box moved up from 7.75 cm because, with a two-line caption, it
   touched the ``\foot`` text.
-  Two figures that each need the full slide go on two slides. A map plus fits on one slide left both illegible.
-  Multi-panel figures (8 panels and up) go to the backup. For slides, make one figure per plot and arrange the panels in LaTeX.
-  Tables: about 28 rows per slide at ``\tiny``, fewer at ``\scriptsize``, booktabs rules.
-  Backup frames come after ``\appendix`` and are titled "Backup: ...". Slides reused from an older deck carry ``\prev{deck name}`` in the title, and ``\graphicspath`` points at the old deck's figures.

Figures for slides (matplotlib)
-------------------------------

-  Use the pituPLOTS ``slides`` theme: 10×5.6 in, dpi 200, fonts at least 9 pt at the size they appear on the slide. Standalone slide figures use title 20, labels 18, ticks 15, legend 14. Don't shrink fonts to fit more
   panels.
-  Use darkgrid on statistics axes and the grey basemap for maps.
-  No figure titles: the slide title or ``\foot`` carries the message. A short corner tag is fine. Few labels, no text boxes or arrows, short legends in one row below or inside the axes without a frame.
-  Save with ``bbox_inches="tight"``, ``pad_inches=0.02``. Large maps go to JPEG at quality 88, at most 2600 px wide.
-  Keep the PDF small: downsample rasters over 2 MB to 200 dpi at slide size. Embedding pages from another PDF (``page=N``) is what makes decks huge. Rendering them to PNG at 150 dpi took one deck from 192 MB to 36 MB.
-  Figures copied from older decks keep their old style on purpose. Flag the ones with small fonts or inner titles for a redraw.

Audiences
---------

The same result needs a different slide for each audience. Pick the mode per talk, and mix layouts within a talk.

================================================ ============================ ================================================================== ================================
Audience                                         Goal                         Layouts                                                            Title style
================================================ ============================ ================================================================== ================================
Working meeting with collaborators               decide things                scientific figure + text, figure card + question, backup tables    1–3 words
Conference talk (12–15 min)                      be remembered for one result divider, assertion–evidence + takeaway, comparison, one big number full-sentence claim
Seminar or job talk                              tell a story, show depth     canvas opener, dividers, assertion–evidence, statement to close    claim
Stakeholders, public, mining or civil protection act on the result            canvas, split canvas, big number, statement; few or no axes        plain-language claim or question
================================================ ============================ ================================================================== ================================

Rules that make a talk land:

-  **Open with a canvas.** One full-bleed image and one question the talk answers ("What happens to Puerto Montt if this fault breaks tomorrow?"). Real photos or a striking map, never a dense figure.
-  **Assertion–evidence.** The title is the claim as a full sentence, the figure is the proof, and the bullets go. Add a ``\takeaway`` when the claim needs a number or a condition.
-  **One number per big-number slide**, with its unit and what it means in everyday terms ("twice the code value").
-  **A divider every 4–6 slides** gives the audience a place to re-enter. Phrase the section as the question it answers.
-  **Close on a statement slide** rather than "Conclusions" with bullets. Use at most one ``\hl{}`` per sentence.
-  Use the accent colour (``\hl``, takeaway bar) for at most one element per slide. If everything is highlighted, nothing is.
-  On impact slides, let the image or number fill the space: no logo, no footer (``[plain]`` frames).

Layout macros
-------------

========================================== =================================================================================
Macro                                      Use
========================================== =================================================================================
``\foot{text}``                            caption or source, tiny grey at the bottom
``\begin{question}...\end{question}``      question to the audience, soft accent box
``\takeaway{text}``                        one claim, solid main-colour bar above the footer
``\prev{tag}``                             grey tag in the title for reused slides
``\hl{words}``                             key words in the main colour, bold
``\paneltag[colour]{label}``               label above a compared panel
``\canvas[credit]{image}{question}``       full-bleed image with a large question on a dark fade; use in a ``[plain]`` frame
``\splitcanvas{image}{kicker}{statement}`` image bleeding on the right, kicker and statement on the left; ``[plain]``
``\bignumber{value}{meaning}{source}``     one large number
``\statement{sentence}``                   one large sentence; use ``\hl`` for the key words
``\divider{n}{question}``                  section divider with a colour band and section number; ``[plain]``
========================================== =================================================================================

``pituplots-slides new <folder> --demo --build`` writes ``demo.tex``, which uses each of them, and renders it.

.. image:: _static/slides_layouts.jpg
   :alt: Layouts

.. image:: _static/slides_palettes.jpg
   :alt: Palettes

Check before sending
--------------------

1. ``latexmk -pdf -interaction=nonstopmode pres.tex``: zero errors, and no visible overfull box over 5 pt.
2. ``pdftoppm -r 80 -png pres.pdf check/p`` and look at every page: nothing overlaps, nothing runs off the slide, figure text is legible, no figure is smaller than it needs to be, the title matches the content.
3. Reread all slide text against "Writing" and delete any bullet without a fact, number, decision or question.
4. Cross-check every number against its source and list the sources per slide in ``NOTES.md``.
5. Report the page count and PDF size.

Typical requests
----------------

What usually gets asked for when building a deck, so the next deck starts there:

-  Start from the previous deck's preamble, logo and title page. Drop the "Today"/outline block.
-  Restyle every new figure with the pituPLOTS slides theme. Keep reused figures as they are, tagged with ``\prev``.
-  Redraw figures at slide size when the axis text is too small, instead of shrinking or cropping.
-  Split overloaded slides in two. Move multi-panel figures and long tables to the backup.
-  Do a text pass for short titles and plain bullets, then a style pass.
-  Put questions for collaborators in the question box, and facts to check in speaker notes.
-  Keep the PDF small enough to email (tens of MB at most).
