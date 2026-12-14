import { useEffect, useState } from 'react'
import { Link, Route, Routes } from 'react-router-dom'
import JobsPage from './pages/JobsPage.jsx'
import JobPage from './pages/JobPage.jsx'
import CandidatePage from './pages/CandidatePage.jsx'
import { applyTheme, savedTheme } from './theme.js'

function Logo() {
  return (
    <span className="logo" aria-hidden="true">
      <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
        <path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z" />
        <path d="M14 3v5h5" />
        <path d="m9 14 2 2 4-4" />
      </svg>
    </span>
  )
}

export default function App() {
  const [theme, setTheme] = useState(savedTheme)
  useEffect(() => applyTheme(theme), [theme])
  const next = theme === 'dark' ? 'light' : 'dark'

  return (
    <>
      <header className="topbar">
        <Link to="/" className="brand"><Logo />Resume Screener</Link>
        <span className="tagline">AI-assisted screening · candidate IDs only, never names</span>
        <span className="spacer" />
        <button className="theme-toggle" onClick={() => setTheme(next)} aria-label={`Switch to ${next} theme`}>
          {theme === 'dark' ? '☀ Light' : '☾ Dark'}
        </button>
      </header>
      <main className="container">
        <Routes>
          <Route path="/" element={<JobsPage />} />
          <Route path="/jobs/:jobId" element={<JobPage />} />
          <Route path="/candidates/:candidateId" element={<CandidatePage />} />
          <Route path="*" element={<p>Page not found. <Link to="/">Back to jobs</Link></p>} />
        </Routes>
      </main>
    </>
  )
}
