import { Link, NavLink, Route, Routes } from 'react-router-dom'
import Analyze from './pages/Analyze'
import Experiments from './pages/Experiments'
import Results from './pages/Results'

const PAGES = [
  ['/', 'Analyze'],
  ['/results', 'Results'],
  ['/experiments', 'Experiments'],
] as const

export default function App() {
  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-inner">
          <Link to="/" className="brand">
            <span className="brand-mark" aria-hidden="true" />
            Resume ATS Analyzer
          </Link>
          <nav aria-label="Pages">
            {PAGES.map(([to, label]) => (
              <NavLink key={to} to={to} end>
                {label}
              </NavLink>
            ))}
          </nav>
        </div>
      </header>
      <main>
        <Routes>
          <Route path="/" element={<Analyze />} />
          <Route path="/results" element={<Results />} />
          <Route path="/experiments" element={<Experiments />} />
          <Route path="*" element={<Analyze />} />
        </Routes>
      </main>
      <footer>
        CSE354 NLP course project. Scores come from NLP models and are not a basis for hiring decisions.
      </footer>
    </div>
  )
}
