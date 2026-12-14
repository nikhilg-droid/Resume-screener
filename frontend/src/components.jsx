export const LABEL_NAMES = {
  SKILL: 'Skill',
  DEGREE: 'Degree',
  COLLEGE: 'College',
  COMPANY: 'Company',
  YEARS_EXP: 'Experience',
}

// "01_strong_match" (a PDF file name) reads as "Strong match". Typed labels are left alone.
export function displayLabel(label) {
  if (!label || !/[_-]/.test(label) || /\s/.test(label)) return label
  const words = label.replace(/^\d+[_-]+/, '').replace(/[_-]+/g, ' ').trim()
  return words ? words[0].toUpperCase() + words.slice(1) : label
}

export function Waiting({ children }) {
  return (
    <p className="muted hint"><span className="spinner" aria-hidden="true" />{children}</p>
  )
}

export const COLD_START = 'The first request after a break can take up to 20 seconds while the server wakes up.'

export function ErrorBox({ error }) {
  if (!error) return null
  return <div className="error" role="alert">{String(error.message || error)}</div>
}

export const scoreTone = (score) => (score >= 70 ? 'good' : score >= 40 ? 'mid' : 'low')

export function ScoreBar({ score }) {
  const tone = scoreTone(score)
  return (
    <div className="score" title={`${score}% of required skills found`}>
      <div className="score-track"><div className={`score-fill ${tone}`} style={{ width: `${score}%` }} /></div>
      <span className={`score-num ${tone}`}>{score}%</span>
    </div>
  )
}

// `fromText` lists skills found by keyword in the resume after the model missed them; they get a marker.
export function Chips({ items, kind = '', fromText = [] }) {
  if (!items?.length) return <span className="muted">—</span>
  return (
    <span className="chips">
      {items.map((s) => fromText.includes(s)
        ? <span key={s} className={`chip ${kind} keyword`} title="Found by keyword in the resume (the model missed it)">{s}*</span>
        : <span key={s} className={`chip ${kind}`}>{s}</span>)}
    </span>
  )
}

// Shows the resume text with each entity the model found highlighted in its label colour.
export function HighlightedResume({ text, entities }) {
  const parts = []
  let pos = 0
  for (const [i, e] of [...entities].sort((a, b) => a.start - b.start).entries()) {
    if (e.start < pos) continue // overlapping spans: keep the first
    if (e.start > pos) parts.push(text.slice(pos, e.start))
    parts.push(
      <mark key={i} className={`ent ent-${e.label}`} title={LABEL_NAMES[e.label] || e.label}>
        {text.slice(e.start, e.end)}
      </mark>,
    )
    pos = e.end
  }
  parts.push(text.slice(pos))
  return (
    <>
      <div className="legend">
        {Object.entries(LABEL_NAMES).map(([k, v]) => <mark key={k} className={`ent ent-${k}`}>{v}</mark>)}
      </div>
      <pre className="resume">{parts}</pre>
    </>
  )
}

const STATUS_TEXT = { new: 'new', shortlisted: 'shortlisted', invited: 'invited', rejected: 'rejected' }

export function StatusBadge({ status }) {
  return <span className={`status status-${status}`}>{STATUS_TEXT[status] || status}</span>
}
