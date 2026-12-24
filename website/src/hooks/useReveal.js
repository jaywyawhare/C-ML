import { useEffect, useRef } from 'react'
import gsap from 'gsap'
import { ScrollTrigger } from 'gsap/ScrollTrigger'

gsap.registerPlugin(ScrollTrigger)

export function slideUp(targets, y, trigger, start, tween) {
  gsap.fromTo(targets,
    { y, opacity: 0 },
    { y: 0, opacity: 1, ease: 'power2.out', scrollTrigger: { trigger, start }, ...tween }
  )
}

export function useReveal(animate) {
  const ref = useRef(null)

  useEffect(() => {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return
    const ctx = gsap.context(() => animate(ref.current))
    return () => ctx.revert()
  }, [])

  return ref
}
