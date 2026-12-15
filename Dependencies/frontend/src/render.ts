// Minimal, safe rendering of model answers: escape everything, then allow paragraphs,
// "- " bullet lists, **bold** and [n] citation markers (turned into buttons).

function escapeHtml(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;')
}

function inline(s: string, valid: Set<number>): string {
  let out = escapeHtml(s).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
  out = out.replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, (_m, group: string) =>
    group.split(',').map((n) => n.trim()).map((n) =>
      valid.has(Number(n))
        ? `<button type="button" class="cite" data-cite="${n}" aria-label="Source ${n}">${n}</button>`
        : '',
    ).join(''),
  )
  return out
}

export function renderAnswer(text: string, citationIndexes: number[]): string {
  const valid = new Set(citationIndexes)
  const blocks = text.replace(/\r/g, '').split(/\n{2,}/)
  return blocks.map((block) => {
    const lines = block.split('\n').filter((l) => l.trim() !== '')
    if (lines.length && lines.every((l) => /^\s*[-*•]\s+/.test(l))) {
      return `<ul>${lines.map((l) => `<li>${inline(l.replace(/^\s*[-*•]\s+/, ''), valid)}</li>`).join('')}</ul>`
    }
    const heading = /^#{1,3}\s+(.*)$/.exec(lines[0] ?? '')
    if (heading && lines.length === 1) return `<h3>${inline(heading[1], valid)}</h3>`
    return `<p>${lines.map((l) => inline(l, valid)).join('<br>')}</p>`
  }).join('')
}

/** Wrap the first occurrence of `needle` in <mark> inside escaped `text` (whitespace-tolerant). */
export function highlight(text: string, needle: string | undefined): string {
  const safe = escapeHtml(text)
  if (!needle) return safe.replace(/\n/g, '<br>')
  const n = escapeHtml(needle.trim()).slice(0, 160)
  const idx = n ? safe.indexOf(n) : -1
  const html = idx < 0 ? safe : `${safe.slice(0, idx)}<mark>${n}</mark>${safe.slice(idx + n.length)}`
  return html.replace(/\n/g, '<br>')
}
