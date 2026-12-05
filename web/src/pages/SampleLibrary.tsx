import { useEffect, useId, useRef, useState } from 'react'
import type { Preset, Presets, ResumePreset } from '../api'
import { Loading } from '../components'

type Kind = 'resume' | 'job'

type Block = { kind: 'h' | 'p'; text: string } | { kind: 'ul'; items: string[] }

const NOUN: Record<Kind, string> = { resume: 'resume', job: 'job description' }

const FIT_CLASS: Record<string, string> = { 'Good Fit': 'good', 'Potential Fit': 'potential', 'No Fit': 'nofit' }

function toBlocks(lines: string[]): Block[] {
  const blocks: Block[] = []
  for (const line of lines.map((l) => l.trim()).filter(Boolean)) {
    const last = blocks.at(-1)
    if (line.startsWith('- ')) {
      if (last?.kind === 'ul') last.items.push(line.slice(2))
      else blocks.push({ kind: 'ul', items: [line.slice(2)] })
    } else {
      blocks.push({ kind: /^\S+$|:$/.test(line) ? 'h' : 'p', text: line.replace(/:$/, '') })
    }
  }
  return blocks
}

function Preview({ preset }: { preset: Preset }) {
  const id = useId()
  const [title, ...lines] = preset.text.split('\n')
  return (
    <article className="preview" aria-labelledby={id}>
      <h3 id={id}>{title}</h3>
      {toBlocks(lines).map((b, i) =>
        b.kind === 'ul' ? (
          <ul key={i}>
            {b.items.map((item, j) => (
              <li key={j}>{item}</li>
            ))}
          </ul>
        ) : b.kind === 'h' ? (
          <h4 key={i}>{b.text}</h4>
        ) : (
          <p key={i}>{b.text}</p>
        ),
      )}
    </article>
  )
}

export default function SampleLibrary({
  kind,
  library,
  error,
  onPick,
  onClose,
}: {
  kind: Kind
  library: Presets | null
  error: string | null
  onPick: (text: Partial<Record<Kind, string>>) => void
  onClose: () => void
}) {
  const ref = useRef<HTMLDialogElement>(null)
  const id = useId()
  const [picked, setPicked] = useState<string | null>(null)
  const noun = NOUN[kind]
  const jobs = new Map(library?.jobs.map((j) => [j.id, j]))
  const items: (Preset | ResumePreset)[] = (kind === 'resume' ? library?.resumes : library?.jobs) ?? []
  const current = items.find((i) => i.id === picked) ?? items[0]
  const resume = library?.resumes.find((r) => kind === 'resume' && r.id === current?.id)
  const currentJob = resume && jobs.get(resume.job)

  useEffect(() => {
    const dialog = ref.current
    if (dialog && !dialog.open) dialog.showModal()
  }, [])

  function use(text: Partial<Record<Kind, string>>) {
    onPick(text)
    ref.current?.close()
  }

  return (
    <dialog
      ref={ref}
      className="library"
      aria-labelledby={id}
      onClose={onClose}
      onClick={(e) => e.target === e.currentTarget && ref.current?.close()}
    >
      <div className="library-inner">
        <header className="library-head">
          <h2 id={id}>Sample {noun}s</h2>
          <button type="button" className="button secondary" onClick={() => ref.current?.close()}>
            Close
          </button>
        </header>
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        {!library && !error && <Loading>Loading samples...</Loading>}
        {current && (
          <>
            <div className="library-body">
              <fieldset className="library-list">
                <legend className="visually-hidden">Choose a {noun}</legend>
                {items.map((item) => (
                  <label key={item.id} className="library-item">
                    <input
                      type="radio"
                      name={`${id}-pick`}
                      checked={item.id === current.id}
                      onChange={() => setPicked(item.id)}
                    />
                    <span className="library-item-title">{item.title}</span>
                    {'job' in item ? (
                      <span className="library-item-meta">
                        <span className={`fit ${FIT_CLASS[item.label] ?? ''}`}>{item.label}</span> for{' '}
                        {jobs.get(item.job)?.title}
                      </span>
                    ) : (
                      <span className="library-item-meta">{item.text.split('\n')[1]}</span>
                    )}
                  </label>
                ))}
              </fieldset>
              <div className="preview-pane">
                <Preview key={current.id} preset={current} />
              </div>
            </div>
            <footer className="library-foot">
              <p className="muted">Hand-written test pairs from the evaluation set, with known expected fit.</p>
              <div className="library-actions">
                {currentJob && (
                  <button
                    type="button"
                    className="button secondary"
                    onClick={() => use({ resume: current.text, job: currentJob.text })}
                  >
                    Use resume and its job
                  </button>
                )}
                <button type="button" className="button" onClick={() => use({ [kind]: current.text })}>
                  Use this {noun}
                </button>
              </div>
            </footer>
          </>
        )}
      </div>
    </dialog>
  )
}
