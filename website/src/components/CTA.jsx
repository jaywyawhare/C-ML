import { Link } from 'react-router-dom'
import { slideUp, useReveal } from '../hooks/useReveal'

export default function CTA() {
  const ref = useReveal(el =>
    slideUp(el.children, 20, el, 'top 85%', { duration: 0.5, stagger: 0.08 }))

  return (
    <div ref={ref} className="cta">
      <h2 style={{ opacity: 0 }}>Start training.</h2>
      <p style={{ opacity: 0 }}>Pure C. Zero dependencies. Maximum control.</p>
      <div className="cta-btns" style={{ opacity: 0 }}>
        <Link className="btn primary" to="/docs/getting_started">
          Get Started
        </Link>
        <a className="btn" href="https://github.com/jaywyawhare/C-ML" target="_blank" rel="noopener">
          View on GitHub
        </a>
      </div>
    </div>
  )
}
