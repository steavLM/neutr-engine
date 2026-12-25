-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
-- Pandoc Lua filter: GitHub-readable Markdown of the NeuTR arXiv paper.
-- Numbers sections, figures, tables, theorems and equations like the PDF, resolves
-- cross-references, and writes math inside HTML (captions, spanned tables) as text.
-- Per-paper settings come from <paper>/md-build.yaml: md_title, md_lines (byline and
-- link lines, Markdown), md_appendix_start (label of the first appendix section), md_pdf.
local APPENDIX_START = nil  -- set from the md_appendix_start metadata field
local num, fignum, tabnum, eqnum, thmnum = {}, {}, {}, {}, {}
local THM = {theorem = true, proposition = true, lemma = true, definition = true, remark = true}
local thm_count, thm_div_seq, thm_seq = 0, {}, 0
local counters, in_app, nf, nt, ne = {0, 0, 0}, false, 0, 0, 0
local LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

local function simplify_tex(t)
  t = t:gsub("\\text%s*{([^}]*)}", "%1"):gsub("\\mathrm%s*{([^}]*)}", "%1")
  t = t:gsub("{\\times}", "×"):gsub("\\times", "×"):gsub("\\pm%s*", "±"):gsub("\\le%s*", "≤ ")
  t = t:gsub("\\mu%s*", "µ"):gsub("\\%%", "%%"):gsub("%^\\circ", "°"):gsub("\\,", " "):gsub("\\;", " ")
  t = t:gsub("%^\\dagger", "†"):gsub("%^\\ddagger", "‡"):gsub("%^\\S", "§"):gsub("\\dagger", "†"):gsub("\\ddagger", "‡")
  t = t:gsub("\\approx%s*", "≈"):gsub("\\ge%s*", "≥ "):gsub("\\to%s*", "→ "):gsub("\\rightarrow%s*", "→ ")
  t = t:gsub("\\epsilon", "ε"):gsub("\\alpha", "α"):gsub("\\beta", "β"):gsub("\\ast%s*", "*"):gsub("\\sim%s*", "~"):gsub("\\cdot%s*", "·"):gsub("\\ldots", "…"):gsub("\\!", "")
  t = t:gsub("%^{([^}]*)}", "<sup>%1</sup>"):gsub("_{([^}]*)}", "<sub>%1</sub>")
  t = t:gsub("%^(%w)", "<sup>%1</sup>")
  t = t:gsub("[{}]", "")
  return t
end

local function clean_display(t)
  t = t:gsub("\\begin{equation%*?}", ""):gsub("\\end{equation%*?}", ""):gsub("\\label{[^}]*}", "")
  return (t:gsub("^%s+", ""):gsub("%s+$", ""))
end

local collect = {
  traverse = "topdown",
  Meta = function(m)
    if m.md_appendix_start then APPENDIX_START = pandoc.utils.stringify(m.md_appendix_start) end
  end,
  Header = function(h)
    if h.level > 3 or h.classes:includes("unnumbered") then return nil end
    if h.identifier == APPENDIX_START then in_app = true; counters = {0, 0, 0} end
    if h.level == 1 then thm_count = 0 end
    counters[h.level] = counters[h.level] + 1
    for l = h.level + 1, 3 do counters[l] = 0 end
    local parts = {}
    for l = 1, h.level do
      local c = counters[l]
      if l == 1 and in_app then c = LETTERS:sub(c, c) end
      parts[#parts + 1] = tostring(c)
    end
    if h.identifier ~= "" then num[h.identifier] = table.concat(parts, ".") end
  end,
  Div = function(d)
    for _, c in ipairs(d.classes) do
      if THM[c] then
        thm_count = thm_count + 1
        local sec = counters[1]
        if in_app then sec = LETTERS:sub(sec, sec) end
        local label = tostring(sec) .. "." .. thm_count
        thm_seq = thm_seq + 1; thm_div_seq[thm_seq] = label
        if d.identifier ~= "" then thmnum[d.identifier] = label end
      end
    end
  end,
  Figure = function(f) nf = nf + 1; if f.identifier ~= "" then fignum[f.identifier] = nf end end,
  Table = function(t) nt = nt + 1; if t.identifier ~= "" then tabnum[t.identifier] = nt end end,
  Math = function(m)
    if m.mathtype == "DisplayMath" then
      for lbl in m.text:gmatch("\\label{([^}]*)}") do ne = ne + 1; eqnum[lbl] = ne end
    end
  end,
}

local function prefix_caption(cap, label)
  local long = cap.long
  if #long > 0 and long[1].content then
    table.insert(long[1].content, 1, pandoc.Strong{pandoc.Str(label)})
    table.insert(long[1].content, 2, pandoc.Space())
  else
    cap.long = {pandoc.Plain{pandoc.Strong{pandoc.Str(label)}}}
  end
  return cap
end

local function anchor(id) return pandoc.RawBlock("html", '<a id="' .. id .. '"></a>') end

local thm_seen = 0
local rewrite_thm = {
  traverse = "topdown",
  Div = function(d)
    local hit = false
    for _, c in ipairs(d.classes) do if THM[c] then hit = true end end
    if not hit then return nil end
    thm_seen = thm_seen + 1
    local label = thm_div_seq[thm_seen]
    local done = false
    d = d:walk{Strong = function(st)
      if done then return nil end
      local word = pandoc.utils.stringify(st):match("^(%a+) %d+$")
      if word then done = true; return pandoc.Strong{pandoc.Str(word .. " " .. label)} end
    end}
    return d
  end,
}

local rewrite = {
  Header = function(h)
    local n = num[h.identifier]
    if n then table.insert(h.content, 1, pandoc.Str(n)); table.insert(h.content, 2, pandoc.Space()) end
    h.level = h.level + 1
    if h.identifier ~= "" then return {anchor(h.identifier), h} end
    return h
  end,
  Figure = function(f)
    local n = fignum[f.identifier]
    if n then f.caption = prefix_caption(f.caption, "Figure " .. n .. ".") end
    f = f:walk{Math = function(m) return pandoc.RawInline("html", simplify_tex(m.text)) end}
    return f
  end,
  Table = function(t)
    local n = tabnum[t.identifier]
    if n then t.caption = prefix_caption(t.caption, "Table " .. n .. ".") end
    if pandoc.write(pandoc.Pandoc{t}, "gfm"):find("<table", 1, true) then
      t = t:walk{Math = function(m) return pandoc.RawInline("html", simplify_tex(m.text)) end}
    end
    if t.identifier ~= "" then return {anchor(t.identifier), t} end
    return t
  end,
  Image = function(img) img.src = img.src:gsub("%.pdf$", ".png"); return img end,
  Math = function(m)
    if m.mathtype == "DisplayMath" then
      local lbl = m.text:match("\\label{([^}]*)}")
      m.text = clean_display(m.text)
      if lbl and eqnum[lbl] then m.text = m.text .. " \\tag{" .. eqnum[lbl] .. "}" end
    end
    return m
  end,
  Link = function(l)
    local ref, kind = l.attributes["reference"], l.attributes["reference-type"]
    if not ref then return nil end
    local prefix = ref:match("^(%a+):")
    local parts, first = {}, nil
    for one in ref:gmatch("[^,]+") do
      local t
      if prefix == "sec" or prefix == "app" then t = num[one]
      elseif prefix == "fig" then t = fignum[one] and tostring(fignum[one])
      elseif prefix == "tab" then t = tabnum[one] and tostring(tabnum[one])
      elseif prefix == "thm" then t = thmnum[one]
      elseif prefix == "eq" then t = eqnum[one] and ("(" .. eqnum[one] .. ")") end
      if not t then io.stderr:write("unresolved ref " .. one .. "\n"); t = one end
      parts[#parts + 1] = t
      first = first or one
    end
    local text = table.concat(parts, " and ")
    if kind == "ref+label" or kind == "ref" then
      local word = ({sec = "Section", app = "Appendix", fig = "Figure", tab = "Table", thm = "Theorem"})[prefix]
      if word then text = word .. (#parts > 1 and "s " or " ") .. text end
    end
    if prefix == "eq" then return pandoc.Str(text) end  -- equations carry \tag numbers, not anchors
    l.content = {pandoc.Str(text)}
    l.target = "#" .. first
    l.attributes = {}
    return l
  end,
}

local finish = {
  Pandoc = function(doc)
    local meta = doc.meta
    local pdf = pandoc.utils.stringify(meta.md_pdf or "")
    local head = {pandoc.Header(1, {pandoc.Str(pandoc.utils.stringify(meta.md_title or ""))})}
    for _, line in ipairs(meta.md_lines or {}) do head[#head + 1] = pandoc.Para(line) end
    head[#head + 1] = pandoc.BlockQuote{pandoc.Para{pandoc.Str("Markdown rendering of the arXiv source in "), pandoc.Code("arxiv/"),
      pandoc.Str(", generated by "), pandoc.Code("docs/papers/md-build/build-md.sh"), pandoc.Str(". The PDF, "),
      pandoc.Link(pdf, pdf), pandoc.Str(", is the reference version.")}}
    head[#head + 1] = pandoc.Header(2, {pandoc.Str("Abstract")})
    for _, b in ipairs(doc.meta.abstract or {}) do head[#head + 1] = b end
    for i = #head, 1, -1 do table.insert(doc.blocks, 1, head[i]) end
    local notes = {}
    for _, r in ipairs(pandoc.utils.references(doc)) do
      if r.note then notes["ref-" .. r.id] = pandoc.utils.stringify(r.note) end
    end
    doc = doc:walk{Div = function(d)
      local note = notes[d.identifier]
      if note and #d.content > 0 and d.content[#d.content].content then
        local inl = d.content[#d.content].content
        inl:insert(pandoc.Space()); inl:insert(pandoc.Str(note .. "."))
      end
      if d.identifier:match("^ref%-") then
        d = d:walk{Link = function(l)
          local s = pandoc.utils.stringify(l.content)
          if s:match("^Https?://") then l.content = {pandoc.Str(s:sub(1, 1):lower() .. s:sub(2))} end
          return l
        end}
      end
      return d
    end}
    for i, b in ipairs(doc.blocks) do
      if b.t == "Div" and b.identifier == "refs" then
        table.insert(doc.blocks, i, pandoc.Header(2, {pandoc.Str("References")}))
        break
      end
    end
    return doc
  end,
}

return {collect, rewrite_thm, rewrite, finish}
