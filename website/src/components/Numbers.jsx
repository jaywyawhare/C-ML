import { slideUp, useReveal } from '../hooks/useReveal'

export default function Numbers() {
  const ref = useReveal(el =>
    slideUp(el.children, 20, el, 'top 80%', { duration: 0.5, stagger: 0.08 }))

  return (
    <div id="numbers" ref={ref} className="numbers">
      <div className="num-item" style={{ opacity: 0 }}>
        <div className="num-val">28</div>
        <div className="num-label">NN Layers</div>
      </div>
      <div className="num-item" style={{ opacity: 0 }}>
        <div className="num-val">9</div>
        <div className="num-label">Optimizers</div>
      </div>
      <div className="num-item" style={{ opacity: 0 }}>
        <div className="num-val">9</div>
        <div className="num-label">Compute targets</div>
      </div>
      <div className="num-item" style={{ opacity: 0 }}>
        <div className="num-val">9</div>
        <div className="num-label">Datasets</div>
      </div>
      <div className="num-item" style={{ opacity: 0 }}>
        <div className="num-val">0</div>
        <div className="num-label">Dependencies</div>
      </div>
    </div>
  )
}
