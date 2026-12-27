// Page layout, figures and tables of the report. All numbers in the tables come from
// tables.json, which python -m conformal.report writes from the result files.

#let tables = json("tables.json")

#let layout(body) = {
  set document(title: "Does the 90 % promise survive?", author: "Ahmed Shaaban")
  set page(paper: "a4", margin: (x: 1.6cm, y: 1.7cm), columns: 2, numbering: "1")
  set columns(gutter: 0.6cm)
  set text(size: 9.5pt, lang: "en")
  set par(justify: true, leading: 0.55em, spacing: 0.75em)
  set heading(numbering: "1")
  show heading: set text(size: 10.5pt)
  show heading: set block(above: 1.1em, below: 0.7em)
  show figure.caption: set text(size: 8.5pt)
  set figure(gap: 0.6em)
  show figure.where(kind: table): set figure.caption(position: top)
  body
}

#let title-block(abstract) = place(top + center, float: true, scope: "parent", clearance: 1.2em)[
  #text(size: 15pt, weight: "bold")[Does the 90 % promise survive?] \
  #text(size: 11pt)[Conformal prediction under distribution shift, and what it costs to repair] \
  #v(0.2em)
  Ahmed Shaaban
  #v(0.3em)
  #block(width: 88%, align(left, abstract))
]

#let data-table(rows, header: (), size: 8pt) = {
  set text(size: size)
  set par(justify: false)
  table(
    columns: rows.first().len(),
    stroke: none,
    inset: (x: 3.5pt, y: 2.2pt),
    align: (x, y) => if x < 2 { left } else { right },
    table.hline(stroke: 0.8pt),
    ..header,
    ..rows.first().map(cell => strong(cell)),
    table.hline(stroke: 0.5pt),
    ..rows.slice(1).flatten(),
    table.hline(stroke: 0.8pt),
  )
}

#let clean-table(caption) = figure(data-table(tables.clean, size: 7.5pt), caption: caption)
#let label-table(caption) = figure(data-table(tables.label, size: 7.5pt), caption: caption)
#let stream-table(caption) = figure(data-table(tables.stream, size: 7.5pt), caption: caption)

#let shift-table(caption) = place(top, float: true, scope: "parent", [#figure(
  data-table(
    tables.shift,
    header: (
      [], [],
      table.cell(colspan: 3, align: center)[*Fashion-MNIST*],
      table.cell(colspan: 3, align: center)[*CIFAR-10*],
    ),
  ),
  caption: caption,
) <tab-shift>])

#let wide-figure(path, caption, name: "fig") = place(top, float: true, scope: "parent", [
  #figure(image(path, width: 100%), caption: caption) #label(name)
])
