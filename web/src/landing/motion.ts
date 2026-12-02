import { useEffect, useState, type MouseEvent, type RefObject } from "react";

const REDUCE = "(prefers-reduced-motion: reduce)";

export function usePrefersReducedMotion(): boolean {
  const [reduce, setReduce] = useState(() => typeof window !== "undefined" && window.matchMedia(REDUCE).matches);
  useEffect(() => {
    const mq = window.matchMedia(REDUCE);
    const on = () => setReduce(mq.matches);
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, []);
  return reduce;
}

/** Adds `.in` to every `.reveal` under `root` once it scrolls into view. */
export function useReveal(root: RefObject<HTMLElement | null>): void {
  useEffect(() => {
    const el = root.current;
    if (!el) return;
    const items = Array.from(el.querySelectorAll<HTMLElement>(".reveal"));
    if (!("IntersectionObserver" in window)) {
      items.forEach((i) => i.classList.add("in"));
      return;
    }
    const io = new IntersectionObserver(
      (entries) => {
        for (const e of entries) {
          if (e.isIntersecting) {
            e.target.classList.add("in");
            io.unobserve(e.target);
          }
        }
      },
      { rootMargin: "0px 0px -10% 0px", threshold: 0.12 },
    );
    items.forEach((i) => io.observe(i));
    return () => io.disconnect();
  }, [root]);
}

/**
 * In-page anchor that never touches location.hash: the app router lives in the hash,
 * so anchors scroll instead of navigating.
 */
export function jumpTo(id: string) {
  return (e: MouseEvent) => {
    e.preventDefault();
    const target = document.getElementById(id);
    if (!target) return;
    const reduce = window.matchMedia(REDUCE).matches;
    target.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
    const focusable = target.querySelector<HTMLElement>("textarea, [data-focus-target]");
    if (focusable) window.setTimeout(() => focusable.focus({ preventScroll: true }), reduce ? 0 : 450);
  };
}
