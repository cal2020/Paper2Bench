// Sections drift in as they are scrolled to. Everything is visible to begin with:
// only content still below the window is held back, and only while motion is
// welcome. If this script is late, fails or never runs, nothing is hidden.

(function () {
  if (window.__p2bReveal) return;
  window.__p2bReveal = true;

  const still = window.matchMedia('(prefers-reduced-motion: reduce)');
  const met = new WeakSet();
  let waiting = [];

  function show(el, moving) {
    el.classList.remove('is-waiting');
    if (!moving) return;
    el.classList.add('is-arriving');
    setTimeout(() => el.classList.remove('is-arriving'), 1300);
  }

  function tick() {
    const height = window.innerHeight || document.documentElement.clientHeight;
    for (const el of document.querySelectorAll('.reveal, .reveal-fade')) {
      if (met.has(el)) continue;
      met.add(el);
      if (still.matches || el.getBoundingClientRect().top < height) continue;
      el.classList.add('is-waiting');
      waiting.push(el);
    }
    waiting = waiting.filter(el => {
      if (!el.isConnected) return false;
      const box = el.getBoundingClientRect();
      if (!still.matches && box.top >= height) return true;
      // What a jump or a fast scroll has already passed is shown without the motion.
      show(el, !still.matches && box.bottom > 0);
      return false;
    });
  }

  function showAll() {
    waiting.forEach(el => show(el, false));
    waiting = [];
  }

  let raf = 0;
  function schedule() {
    if (raf) return;
    raf = requestAnimationFrame(() => { raf = 0; tick(); });
  }

  window.addEventListener('scroll', schedule, { passive: true });
  window.addEventListener('resize', schedule);
  window.addEventListener('beforeprint', showAll);
  still.addEventListener('change', schedule);
  schedule();
  // Catches content added later, and embedded pages where a scroll made by a
  // script fires no scroll event.
  setInterval(tick, 200);

  // React hook (kept for compatibility)
  function useInView(ref, options = {}) {
    const [inView, setInView] = React.useState(false);
    React.useEffect(() => {
      const el = ref.current;
      if (!el) return;
      const check = () => {
        if (el.getBoundingClientRect().top < window.innerHeight) setInView(true);
      };
      check();
      window.addEventListener('scroll', check, { passive: true });
      return () => window.removeEventListener('scroll', check);
    }, [ref]);
    return inView;
  }
  window.useInView = useInView;
})();
