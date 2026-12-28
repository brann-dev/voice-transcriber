import { memo } from 'react'
import type { ReactNode } from 'react'
import { parseMarkdownLite, speakerClasses, splitError } from '../logic'
import type { Inline, MarkdownBlock } from '../logic'
import type { TranscriptLine } from '../types'

/** The plain sentence of an error, with its technical lines folded away under it. */
export function ErrorText({ text }: { text: string }) {
  const { message, details } = splitError(text)
  return (
    <div className="error-text">
      <div>{message}</div>
      {details ? (
        <details className="error-details">
          <summary>Details</summary>
          <pre>{details}</pre>
        </details>
      ) : null}
    </div>
  )
}

export function ErrorBanner({ text, children, onDismiss }: { text: string; children?: ReactNode; onDismiss?: () => void }) {
  if (!text) return null
  return (
    <div className="banner error" role="alert">
      <ErrorText text={text} />
      {children || onDismiss ? (
        <div className="row">
          {children}
          {onDismiss ? (
            <button type="button" className="btn" onClick={onDismiss}>
              Dismiss
            </button>
          ) : null}
        </div>
      ) : null}
    </div>
  )
}

/** A bar that fills up, or one that moves when nobody can say how much is left. */
export function ProgressBar({ percent, moving = false, label }: { percent: number; moving?: boolean; label: string }) {
  const at = Math.max(0, Math.min(100, percent))
  return (
    <div
      className="progress-track"
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={moving ? undefined : Math.round(at)}
    >
      {moving ? <div className="progress-fill moving" /> : <div className="progress-fill" style={{ width: `${Math.max(1, at)}%` }} />}
    </div>
  )
}

const Line = memo(function Line({ line, colour }: { line: TranscriptLine; colour: string }) {
  return (
    <p className="line">
      <time>{line.time}</time>
      <b className={colour}>{line.who}:</b>
      {line.text}
    </p>
  )
})

export const TranscriptLines = memo(function TranscriptLines({ lines, myName }: { lines: TranscriptLine[]; myName: string }) {
  const colours = speakerClasses(lines, myName)
  return lines.map((line, i) => <Line key={i} line={line} colour={colours.get(line.who) ?? 'who'} />)
})

function Words({ content }: { content: Inline[] }) {
  return content.map((part, i) => (part.bold ? <strong key={i}>{part.text}</strong> : <span key={i}>{part.text}</span>))
}

function Blocks({ blocks }: { blocks: MarkdownBlock[] }): ReactNode {
  return blocks.map((block, i) => {
    if (block.kind === 'heading') {
      const Tag = block.level === 3 ? 'h4' : 'h5'
      return (
        <Tag key={i}>
          <Words content={block.content} />
        </Tag>
      )
    }
    if (block.kind === 'paragraph') {
      return (
        <p key={i}>
          <Words content={block.content} />
        </p>
      )
    }
    const items = block.items.map((item, j) => (
      <li key={j}>
        <Words content={item.content} />
        <Blocks blocks={item.children} />
      </li>
    ))
    return block.ordered ? (
      <ol key={i} start={block.start}>
        {items}
      </ol>
    ) : (
      <ul key={i}>{items}</ul>
    )
  })
}

/** A summary or a set of notes. Its text becomes React text: nothing in it can be markup. */
export const Markdown = memo(function Markdown({ text }: { text: string }) {
  return (
    <div className="note-box">
      <Blocks blocks={parseMarkdownLite(text)} />
    </div>
  )
})
