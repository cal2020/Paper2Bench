// Paper2Bench — Editorial site shell
// Composes: Nav, Hero, then the sections in the order listed in App, Footer.

// The colour theme. Until the visitor picks one, the page follows the system setting, also while it is open.
const siteTheme = (() => {
  const root = document.documentElement;
  const system = window.matchMedia('(prefers-color-scheme: dark)');
  const listeners = new Set();
  const saved = () => {
    try {
      const mode = localStorage.getItem('p2b-mode');
      return mode === 'dark' || mode === 'light' ? mode : null;
    } catch { return null; }
  };
  let chosen = saved();
  const current = () => chosen || (system.matches ? 'dark' : 'light');
  const apply = () => {
    root.setAttribute('data-mode', current());
    // The browser's own bar takes the page background.
    const colour = getComputedStyle(root).getPropertyValue('--bg').trim();
    let bars = [...document.querySelectorAll('meta[name="theme-color"]')];
    if (!bars.length) {
      const bar = document.createElement('meta');
      bar.name = 'theme-color';
      document.head.append(bar);
      bars = [bar];
    }
    if (colour) bars.forEach(bar => { bar.content = colour; });
    listeners.forEach(listener => listener(current()));
  };
  system.addEventListener('change', apply);
  apply();
  return {
    current,
    choose(mode) {
      chosen = mode;
      try { localStorage.setItem('p2b-mode', mode); } catch {}
      apply();
    },
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
})();

function ThemeToggle() {
  const [mode, setMode] = React.useState(siteTheme.current);
  React.useEffect(() => siteTheme.subscribe(setMode), []);
  const next = mode === 'dark' ? 'light' : 'dark';
  return (
    <button type="button" className="icon-toggle" onClick={() => siteTheme.choose(next)} aria-label={`Switch to ${next} mode`} title={mode === 'dark' ? 'Light mode' : 'Dark mode'}>
      {mode === 'dark' ? (
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
          <circle cx="12" cy="12" r="4"/>
          <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/>
        </svg>
      ) : (
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
          <path d="M21 12.79A9 9 0 1 1 11.21 3a7 7 0 0 0 9.79 9.79z"/>
        </svg>
      )}
    </button>
  );
}

// Every section of the home page, in page order. The third entry is the short name for the bar on wide screens.
const SITE_SECTIONS = [
  ['walkthrough', 'How a paper becomes a draft', 'How it works'],
  ['diff', 'The agent brief and the reference plan'],
  ['examples', 'Five example drafts', 'Examples'],
  ['draft-check', 'Checking a draft against its paper', 'Draft check'],
  ['real-paper', 'A recorded run on a real paper', 'Real paper'],
  ['demo', 'Try the demo', 'Try the demo'],
  ['repro-runtime', 'The reproducibility runtime'],
  ['capabilities', 'What this version covers'],
  ['install', 'Install', 'Install'],
];

function siteSections() {
  // The detail page has no sections of its own, and does not load the records that decide which ones exist.
  const home = window.ExampleApp ? 'index.html' : '';
  const absent = { 'draft-check': !window.P2B_CHECKER_DEMO, 'real-paper': !home && !window.P2B_REAL_PAPER };
  return SITE_SECTIONS.filter(([id]) => !absent[id]).map(([id, name, short]) => ({ href: home + '#' + id, name, short }));
}

function Nav() {
  const [open, setOpen] = React.useState(false);
  const bar = React.useRef(null);
  const button = React.useRef(null);
  const sections = siteSections();
  const guide = window.P2B_RELEASE.repository + '/blob/main/IMPLEMENTATION.md';
  React.useEffect(() => {
    if (!open) return undefined;
    const onKey = event => {
      if (event.key !== 'Escape') return;
      setOpen(false);
      button.current?.focus();
    };
    const onElsewhere = event => { if (!bar.current?.contains(event.target)) setOpen(false); };
    document.addEventListener('keydown', onKey);
    document.addEventListener('pointerdown', onElsewhere);
    document.addEventListener('focusin', onElsewhere);
    return () => {
      document.removeEventListener('keydown', onKey);
      document.removeEventListener('pointerdown', onElsewhere);
      document.removeEventListener('focusin', onElsewhere);
    };
  }, [open]);
  return (
    <React.Fragment>
      <a className="skip-link" href="#content">Skip to the content</a>
      <nav className="nav" aria-label="Main" ref={bar}>
        <div className="container nav-inner">
          <a href="index.html" className="brand-link" aria-label="Paper2Bench home">
            <span className="brand">Paper2Bench</span>
            <span className="brand-version">v{window.P2B_RELEASE.version}</span>
          </a>
          <div className="nav-links">
            <div className="nav-main">
              {sections.filter(section => section.short).map(section => <a key={section.href} href={section.href}>{section.short}</a>)}
              <a href={guide} target="_blank" rel="noreferrer">Guide ↗</a>
            </div>
            <a className="icon-link" href={window.P2B_RELEASE.repository} target="_blank" rel="noreferrer" aria-label="GitHub repository" title="GitHub">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" aria-hidden>
                <path d="M12 .5C5.65.5.5 5.65.5 12c0 5.08 3.29 9.39 7.86 10.91.58.1.79-.25.79-.56v-2.16c-3.2.7-3.87-1.36-3.87-1.36-.52-1.32-1.27-1.67-1.27-1.67-1.04-.71.08-.7.08-.7 1.15.08 1.76 1.18 1.76 1.18 1.03 1.76 2.7 1.25 3.36.96.1-.75.4-1.25.73-1.54-2.55-.29-5.24-1.28-5.24-5.69 0-1.26.45-2.29 1.18-3.09-.12-.29-.51-1.46.11-3.04 0 0 .97-.31 3.18 1.18a11 11 0 0 1 5.79 0c2.21-1.49 3.18-1.18 3.18-1.18.62 1.58.23 2.75.11 3.04.74.8 1.18 1.83 1.18 3.09 0 4.42-2.69 5.4-5.26 5.68.41.36.78 1.06.78 2.14v3.18c0 .31.21.67.8.56 4.57-1.52 7.85-5.83 7.85-10.91C23.5 5.65 18.35.5 12 .5z"/>
              </svg>
            </a>
            <ThemeToggle />
            <button type="button" className="menu-toggle" ref={button} aria-expanded={open} aria-controls="site-menu" onClick={() => setOpen(!open)}>
              <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" aria-hidden>
                <path d={open ? 'M3 3l10 10M13 3L3 13' : 'M1.5 5h13M1.5 11h13'}/>
              </svg>
              Menu
            </button>
          </div>
        </div>
        <div className="site-menu" id="site-menu" hidden={!open}>
          <ul className="container">
            {sections.map(section => <li key={section.href}><a href={section.href} onClick={() => setOpen(false)}>{section.name}</a></li>)}
            <li><a href={guide} target="_blank" rel="noreferrer" onClick={() => setOpen(false)}>Implementation guide ↗</a></li>
            <li><a href={window.P2B_RELEASE.repository} target="_blank" rel="noreferrer" onClick={() => setOpen(false)}>Source on GitHub ↗</a></li>
          </ul>
        </div>
      </nav>
      <span id="content" tabIndex={-1} />
    </React.Fragment>
  );
}

const COPY_MESSAGES = {
  copied: 'Copied to the clipboard.',
  blocked: 'Your browser could not copy this. The command is selected: press Ctrl+C or ⌘C, or hold it to copy.',
};

// A command wraps between its words, then after a slash, so that an option such as --execution stays in one piece.
function CommandText({ cmd }) {
  return cmd.split(' ').map((word, i) => (
    <React.Fragment key={i}>
      {i > 0 && ' '}
      {word.length < 18 ? <span className="word">{word}</span>
        : word.match(/[^/]*\/|[^/]+$/g).map((part, j) => <React.Fragment key={j}>{part}<wbr /></React.Fragment>)}
    </React.Fragment>
  ));
}

function Copyable({ cmd, dark }) {
  const [state, setState] = React.useState('');
  const command = React.useRef(null);
  const timer = React.useRef(0);
  React.useEffect(() => () => clearTimeout(timer.current), []);
  const copy = async () => {
    let done = false;
    try {
      await navigator.clipboard.writeText(cmd);
      done = true;
    } catch {
      // Older browsers and embedded pages: select the command, so it can also be copied by hand.
      window.getSelection()?.selectAllChildren(command.current);
      try { done = document.execCommand('copy'); } catch {}
    }
    clearTimeout(timer.current);
    setState(done ? 'copied' : 'blocked');
    if (done) timer.current = setTimeout(() => setState(''), 2400);
  };
  return (
    <div className={`code-block ${state}`} style={dark ? { background: 'var(--surface-2)', borderColor: 'var(--rule-strong)' } : null}>
      <span className="prompt" aria-hidden>$</span>
      <span className="command" ref={command}><CommandText cmd={cmd} /></span>
      <button type="button" className={`copy-btn ${state === 'copied' ? 'copied' : ''}`} aria-label={state === 'copied' ? 'Copied' : 'Copy the command ' + cmd} onClick={copy}>
        {state === 'copied' ? '✓ copied' : 'copy'}
      </button>
      <span className="copy-message" aria-live="polite">{COPY_MESSAGES[state] || ''}</span>
    </div>
  );
}

function TypeCycle({ words, intervalMs = 1800, typeMs = 75, eraseMs = 40 }) {
  const [idx, setIdx] = React.useState(0);
  const [text, setText] = React.useState(words[0]);
  const [phase, setPhase] = React.useState('hold'); // typing | hold | erasing
  React.useEffect(() => {
    const current = words[idx];
    let t;
    if (phase === 'hold') {
      t = setTimeout(() => setPhase('erasing'), intervalMs);
    } else if (phase === 'erasing') {
      if (text === '') {
        const next = (idx + 1) % words.length;
        setIdx(next); setPhase('typing');
      } else {
        t = setTimeout(() => setText(text.slice(0, -1)), eraseMs);
      }
    } else {
      if (text === current) {
        setPhase('hold');
      } else {
        t = setTimeout(() => setText(current.slice(0, text.length + 1)), typeMs);
      }
    }
    return () => clearTimeout(t);
  }, [text, phase, idx, words, intervalMs, typeMs, eraseMs]);
  // Longest word reserves layout space so cycling never re-flows the
  // heading vertically when a shorter word is typed.
  const longest = React.useMemo(
    () => words.reduce((a, w) => (w.length > a.length ? w : a), ''),
    [words]
  );
  return (
    <span className="type-cycle">
      <span className="type-cycle-ghost" aria-hidden>{longest}</span>
      <span className="type-cycle-text italic-accent">
        {text}
        <span className="type-cursor" aria-hidden>|</span>
      </span>
    </span>
  );
}

function Hero() {
  const D = window.P2B_DATA;
  return (
    <header className="hero container">
      <div className="hero-grid">
        <div className="hero-copy">
          <div className="release-eyebrow reveal"><span className="release-dot" /> Open source · alpha v{window.P2B_RELEASE.version}</div>
          <h1 className="reveal">
            Papers become <span className="italic-accent">protocols.</span><br />Evidence follows.
          </h1>
          <p className="lede reveal" data-delay="1">
            Paper2Bench turns a research paper into a draft benchmark task for AI coding agents. A person reviews the draft, an isolated worker runs the task, and separate code scores the result.
          </p>
          {window.P2B_REAL_PAPER && <a className="text-link paper-hero-link reveal" href="#real-paper">Inspect the recorded real-paper run ↘</a>}
        </div>
        <div className="install-card reveal" data-delay="1">
          <div className="install-card-head">
            <span className="label accent">Try it on your machine</span>
          </div>
          <h2>No model required.</h2>
          <div className="install-step">
            <span className="install-step-num" aria-hidden>1</span>
            <div className="install-step-body">
              <span className="install-step-label">Install Paper2Bench</span>
              <Copyable cmd={D.install.pip} />
            </div>
          </div>
          <div className="install-step">
            <span className="install-step-num" aria-hidden>2</span>
            <div className="install-step-body">
              <span className="install-step-label">Fetch the worker image and check Docker</span>
              <Copyable cmd="docker pull python:3.11-slim && paper2bench doctor --execution" />
            </div>
          </div>
          <p className="install-note">Needs Python 3.10 or newer. Isolated runs also need Docker. <a className="text-link" href="#install">Full setup ↘</a></p>
        </div>
      </div>
      <a className="hero-scroll-cue" href="#walkthrough">
        <span>See how it works</span>
        <span className="hero-scroll-arrow" aria-hidden>↓</span>
      </a>
    </header>
  );
}

function WalkthroughSection() {
  return (
    <section className="section walkthrough-section container" id="walkthrough">
      <window.Walkthrough />
    </section>
  );
}

function DiffSection() {
  return (
    <section className="section container" id="diff">
      <h2 className="section-title reveal">
        Inspect <span className="italic-accent">agent instructions</span> beside a <span className="italic-accent">reference draft.</span>
      </h2>
      <div className="reveal" data-delay="1" style={{ marginTop: 36 }}>
        <p className="scope-note">These examples come from the original project and show what drafting produces. Each reference plan still needs a person's review, and a similar conclusion alone does not validate a run or its fidelity to the paper.</p>
        <window.FullDiff />
      </div>
    </section>
  );
}

const exampleCount = (number, noun) => <span className="count">{number} {noun}{number === 1 ? '' : 's'}</span>;
const EXAMPLE_WORDS = { llm_evaluation: 'LLM evaluation', novel_architecture: 'New architecture', empirical_study: 'Empirical study' };
const exampleWord = value => EXAMPLE_WORDS[value] || value.replace(/_/g, ' ');

function Examples() {
  const D = window.P2B_DATA;
  return (
    <section className="section container" id="examples">
      <h2 className="section-title reveal">
        Five paper drafts, open for inspection.
      </h2>
      <p className="section-lede reveal">Open a paper to see the questions, experiments and reference plan drafted from it. They come from the original project and are illustrations, not validated reproductions of the papers.</p>
      <div className="examples-grid" style={{ marginTop: 36 }}>
        {D.papers.map((paper, i) => (
          <a
            key={paper.id}
            className="example-card reveal"
            data-delay={Math.min(i, 5)}
            href={`example.html?paper=${paper.id}`}
          >
            <div className="example-card-num">{String(i + 1).padStart(2, '0')}</div>
            <div className="example-card-title">{paper.title}</div>
            <div className="example-card-meta">{paper.authors} · {paper.year} · {paper.field}</div>
            <div className="example-card-rq">“{paper.rq}”</div>
            <div className="example-card-foot">
              <span>{exampleWord(paper.type)}</span>
              <span>{exampleCount(paper.counts.rqs, 'question')} · {exampleCount(paper.counts.leaves, 'experiment')} · {exampleCount(paper.counts.datasets, 'dataset')}</span>
            </div>
          </a>
        ))}
      </div>
    </section>
  );
}

function Install() {
  const R = window.P2B_RELEASE;
  return (
    <section className="section container" id="install">
      <div className="section-head reveal"><span className="label accent">Run it yourself</span><span className="rule" /></div>
      <h2 className="section-title reveal">Inspect the source. <span className="italic-accent">Run the examples.</span></h2>
      <p className="section-lede reveal">The isolated examples need Python 3.10 or newer and a running Docker engine. To draft a task from a paper you also choose a language model, local or hosted, in a runtime profile. A hosted model needs its own key.</p>
      <div className="install-grid reveal">
        <div><span className="label">1 · get the source and install it</span><Copyable cmd={'git clone ' + R.repository + '.git'} /><Copyable cmd="cd Paper2Bench && python -m pip install -e '.[dev]'" /></div>
        <div><span className="label">2 · fetch the worker image and check Docker</span><Copyable cmd="docker pull python:3.11-slim" /><Copyable cmd="paper2bench doctor --execution" /></div>
      </div>
      <div className="release-links reveal"><a className="primary-button" href={R.repository + '/blob/main/IMPLEMENTATION.md'} target="_blank" rel="noreferrer">Read the implementation guide ↗</a><a className="text-link" href={R.repository + '/tree/main/examples'} target="_blank" rel="noreferrer">Browse examples and runtime profiles ↗</a></div>
    </section>
  );
}

function Footer() {
  const R = window.P2B_RELEASE;
  return (
    <footer className="container footer">
      <span>Paper2Bench · v{R.version} · MIT license</span>
      <span>Extends the <a href={R.upstream} target="_blank" rel="noreferrer">original project ↗</a></span>
      <span><a href={R.repository} target="_blank" rel="noreferrer">Source on GitHub ↗</a></span>
    </footer>
  );
}

function MadeBy() {
  const authors = [
    { name: 'Zhen Wang',     url: 'https://zhenwang9102.github.io/' },
    { name: 'Abhay Anand',   url: 'https://abhayanand.com' },
    { name: 'Zhongyan Luo',  url: 'https://www.linkedin.com/in/zhongyan-luo-a85439264/' },
  ];
  return (
    <section className="section container made-by-section">
      <div className="made-by reveal">
        <span className="label">Authors of the original project</span>
        <div className="made-by-names">
          {authors.map((a, i) => (
            <React.Fragment key={a.url}>
              <a className="made-by-name" href={a.url} target="_blank" rel="noreferrer">
                {a.name}
                <span className="made-by-arrow" aria-hidden> ↗</span>
              </a>
              {i < authors.length - 1 && <span className="made-by-sep" aria-hidden>·</span>}
            </React.Fragment>
          ))}
        </div>
      </div>
    </section>
  );
}

// The browser looks for the anchor in the address before the sections are drawn, and finds nothing.
// Go there once they exist, unless the visitor is already somewhere on the page.
function openAtAnchor() {
  let target = null;
  try { target = document.getElementById(decodeURIComponent(window.location.hash.slice(1))); } catch {}
  if (target && !window.scrollY) target.scrollIntoView({ behavior: 'instant' });
}

function App() {
  React.useEffect(openAtAnchor, []);
  return (
    <React.Fragment>
      <Nav />
      <Hero />
      <main>
        {/* From a paper to a draft. */}
        <WalkthroughSection />
        <DiffSection />
        <Examples />
        {window.CheckerDemo && <window.CheckerDemo />}
        {/* From a draft to evidence. */}
        <RealPaperStudy />
        <ExecutionDemo />
        <ReproWorkbench />
        <ReleaseCapabilities />
        <Install />
        <MadeBy />
      </main>
      <Footer />
    </React.Fragment>
  );
}

function ReleaseCapabilities() {
  const entries = [
    ['01', 'Choose the runtime', 'The author, reference, agent and judge roles can each use a local Ollama model, hosted OpenAI or Anthropic, or a compatible endpoint you name. There is no automatic fallback to the cloud.'],
    ['02', 'Keep evidence attached', 'Passages of the paper are indexed and cited exactly. What was left out of the model’s limited context stays visible, and generated requirements stay drafts to be reviewed.'],
    ['03', 'Run within a boundary', 'Tasks run in isolated Docker workers, on pinned SSH workers, or on NVIDIA devices you select. A broker on the controller’s side keeps model credentials out of the code under test.'],
    ['04', 'Preserve the experiment', 'Reviewed protocols and seed schedules are frozen. Installed scorers recompute the metrics, drafting stages are checkpointed, and unknown outcomes are kept until someone settles them.']
  ];
  return (
    <section className="section container" id="capabilities" aria-labelledby="capabilities-title">
      <div className="section-head reveal"><span className="label accent">What this version covers</span><span className="rule" /><span className="label">v{window.P2B_RELEASE.version}</span></div>
      <h2 className="section-title reveal" id="capabilities-title">From a paper draft to <span className="italic-accent">inspectable evidence.</span></h2>
      <div className="capability-list">
        {entries.map(([n, title, description]) => (
          <article className="capability-row reveal" key={n}>
            <span className="capability-number">{n}</span><h3>{title}</h3><p>{description}</p>
          </article>
        ))}
      </div>
      <p className="scope-note reveal">Local Docker and Llama fixtures were exercised. Hosted accounts, external SSH hosts and physical NVIDIA execution remain unverified. Full training and simulation integrations require additional method plugins.</p>
    </section>
  );
}

function ExecutionDemo() {
  const R = window.P2B_RELEASE;
  const [scenarioId, setScenarioId] = React.useState('linear');
  const [result, setResult] = React.useState(null);
  const scenario = R.scenarios.find(item => item.id === scenarioId);
  const choose = (id) => { setScenarioId(id); setResult(null); };
  const run = () => setResult(window.P2B_runBrowserFixture(scenarioId));
  // Two scenarios calculate here; the other two only open a saved record, and their button should not look the same.
  const computes = scenario.kind === 'Browser computation';
  return (
    <section className="section container" id="demo" aria-labelledby="demo-title">
      <div className="section-head reveal"><span className="label accent">Try the demo</span><span className="rule" /><span className="label">Browser only · no API key</span></div>
      <h2 className="section-title reveal" id="demo-title">Explore the <span className="italic-accent">execution evidence.</span></h2>
      <p className="section-lede reveal">Run two small computations in your browser, or open the saved records of two earlier runs: one in Docker, one with Docker and a local model. This page never starts a container or calls a model.</p>
      <div className="execution-demo reveal">
        <div className="demo-selector" role="group" aria-label="Choose an execution scenario">
          {R.scenarios.map(item => <button type="button" key={item.id} aria-pressed={scenarioId === item.id} className={scenarioId === item.id ? 'scenario-button active' : 'scenario-button'} onClick={() => choose(item.id)}>{item.title}<span>{item.kind}</span></button>)}
        </div>
        <div className="demo-detail">
          <div className="demo-heading"><span className="label accent">{scenario.paradigm}</span><span className="evidence-chip">{scenario.kind}</span></div>
          <h3>{scenario.title}</h3>
          <p className="demo-description">{scenario.description}</p>
          <ol className="demo-stages">{scenario.stages.map((step, i) => <li key={step}><span>{String(i + 1).padStart(2, '0')}</span>{step}</li>)}</ol>
          <dl className="demo-facts">{scenario.facts.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
          <div className="demo-action-row"><button className={computes ? 'primary-button' : 'primary-button quiet'} type="button" onClick={run}>{computes && <span aria-hidden>▶</span>}{scenario.button}</button><a className="text-link" href={R.repository + '/blob/main/' + scenario.source} target="_blank" rel="noreferrer">Inspect source ↗</a></div>
          <div className="demo-result" role="status" aria-live="polite" aria-atomic="true">
            {result ? <React.Fragment><span className="label accent">{result.origin}</span><strong>{result.result}</strong><p>{result.detail}</p></React.Fragment> : <p>Choose a scenario, then press the button above. Its result appears here.</p>}
          </div>
          <p className="demo-scope">{scenario.scope}</p>
          <details className="demo-reproduce"><summary>Run the Python version yourself</summary><Copyable cmd={scenario.command} /><p>Use the repository checkout and staged Docker image. The local-model probe additionally needs the named Ollama model installed. See the <a className="text-link" href={R.repository + '/blob/main/IMPLEMENTATION.md'} target="_blank" rel="noreferrer">implementation guide</a> for setup and limits.</p></details>
        </div>
      </div>
      <div className="verification-strip reveal"><div><strong>{R.tests}</strong><span>tests passed in the recorded run</span></div><div><strong>3</strong><span>fixed seeds, on made-up data</span></div><div><strong>1 → 0</strong><span>model calls: first run → replay</span></div><p>Test run of {R.testDate}. Example runs of {R.evidenceDate}. The optional runtime below has its own tests. These examples show how the software behaves on made-up data, not that a published paper was reproduced. <a className="text-link" href="verification.json" target="_blank" rel="noreferrer">View the sanitized evidence summary ↗</a></p></div>
    </section>
  );
}

const REPRO_BOUNDARIES = [
  {
    id: 'freeze', title: 'Frozen experiments', tag: 'Identity before execution',
    description: 'Keep source text, data, code, image, settings and evaluator attached to one immutable experiment. Resolve missing scientific settings before the run is allowed to start.',
    steps: ['Verify exact source quotations', 'Freeze the complete specification', 'Create a new identity for changes'],
    facts: [['Identity includes', 'Source · data · code · image · seed · evaluator'], ['Missing settings', 'Unresolved entries block freezing'], ['Result meaning', 'Execution and scientific fidelity remain separate']],
    note: 'Matching a source quotation establishes its location. It does not establish that the implementation faithfully reproduces the method.',
    sources: [['Frozen contracts', 'paper2bench/repro/models.py'], ['Freeze boundary', 'paper2bench/repro/engine.py']],
    checks: 'tests/repro/test_engine.py',
  },
  {
    id: 'scoring', title: 'Independent scoring', tag: 'Score outside the candidate',
    description: 'Candidates return predictions or selected item indices. The trusted evaluator recomputes accuracy, knapsack feasibility, objective value and an exact bounded optimum from those outputs.',
    steps: ['Validate the output contract', 'Recompute feasibility and objective', 'Retain predictions and uncertainty'],
    facts: [['Task families', 'Numeric classification · zero-one knapsack'], ['Knapsack failures', 'Duplicate, invalid or overweight selections receive zero'], ['Oracle work', 'Input bounds limit the exact reference computation']],
    note: 'The selected optimization report is a synthetic software fixture. A correct score on that fixture is separate from the published Adam paper experiment above.',
    sources: [['Trusted evaluator', 'paper2bench/repro/evaluation.py'], ['Typed outputs', 'paper2bench/repro/models.py']],
    checks: 'tests/repro/test_optimization.py',
  },
  {
    id: 'workers', title: 'Fenced remote workers', tag: 'A stale worker cannot publish',
    description: 'Each assignment has a worker identity, lease and fencing token. After replacement or cancellation, an old worker cannot overwrite the authoritative result. Worker credentials are scoped separately from operator credentials.',
    steps: ['Claim a compatible assignment', 'Renew the current lease', 'Validate completion before scoring'],
    facts: [['Worker input', 'Code and public task inputs; no held-out labels'], ['Publication', 'Current worker identity and fencing token required'], ['Credentials', 'Worker scope does not grant administrator routes']],
    note: 'Remote measurements are worker declarations, not hardware attestation. Local-only experiments reject remote placement; this site never enrolls or contacts a worker.',
    sources: [['Remote protocol', 'paper2bench/repro/remote.py'], ['Authenticated API', 'paper2bench/repro/api.py']],
    checks: 'tests/repro/test_remote_api.py',
  },
  {
    id: 'isolation', title: 'Crash and parser boundaries', tag: 'Bound work inside the container',
    description: 'A trusted container supervisor arms its deadline before reading candidate input. The deadline survives a controller crash. PDF parsing also runs inside a bounded container rather than inside the controller process.',
    steps: ['Stage a pinned image explicitly', 'Arm limits before untrusted input', 'Retain outcome and cleanup evidence'],
    facts: [['Candidate code', 'No network · read-only root · UID/GID 65534'], ['Controller crash', 'The in-container deadline remains active'], ['PDF scope', 'Text-bearing PDFs; bounded pages, text and output']],
    note: 'The supervisor retains narrowly required capabilities inside the container; candidate code has none. This single-operator boundary does not establish hostile multi-tenant isolation. OCR and equation reconstruction are unsupported.',
    sources: [['Container supervisor', 'paper2bench/repro/runtime.py'], ['Isolated PDF parser', 'paper2bench/repro/parsers.py']],
    checks: 'tests/repro/test_runtime.py',
  },
  {
    id: 'quotas', title: 'Shared model quotas', tag: 'Reserve before dispatch',
    description: 'Use one durable call and output-token allowance across authoring and evaluated model runs. Reserve exposure before a request; keep uncertain outcomes visible instead of silently issuing another potentially billable call.',
    steps: ['Reserve shared quota', 'Dispatch one bounded request', 'Reconcile usage or retain uncertainty'],
    facts: [['Shared limits', 'Provider calls and output-token allowance'], ['Ambiguous timeout', 'Unknown outcome remains in the ledger'], ['Dollar cost', 'Unknown without a verified price schedule']],
    note: 'Quotas bound declared requests; they are not a promise about an external provider’s final invoice. Model family, hosting location and evaluated method remain separate choices.',
    sources: [['Durable budget ledger', 'paper2bench/repro/budgets.py'], ['Provider boundary', 'paper2bench/repro/providers.py']],
    checks: 'tests/repro/test_budgets.py',
  },
  {
    id: 'studies', title: 'Multi-seed replay', tag: 'Keep every prespecified trial',
    description: 'Freeze candidate and baseline trials for every seed before execution. The paired analysis resamples seed pairs and shared test cases; failed or incomplete trials block the primary numerical verdict.',
    steps: ['Register the complete seed schedule', 'Keep every outcome and resource record', 'Recompute scores from a bounded bundle'],
    facts: [['Uncertainty', 'Paired crossed bootstrap over seeds and cases'], ['Replay behavior', 'Checks artifacts and scores; never reruns candidate code'], ['Published synthetic study', 'Inconclusive; no successful-only selection']],
    note: 'A full study bundle supports numerical replay, not publisher authentication or verified seed consumption. The selected evidence ZIP below contains reports and hashes, not that full replay bundle.',
    sources: [['Prespecified study', 'paper2bench/repro/studies.py'], ['Portable study replay', 'paper2bench/repro/study_bundles.py']],
    checks: 'tests/repro/test_study_bundles.py',
  },
];

function ReproWorkbench() {
  const R = window.P2B_RELEASE;
  const [boundaryId, setBoundaryId] = React.useState('freeze');
  const selected = REPRO_BOUNDARIES.find(item => item.id === boundaryId) || REPRO_BOUNDARIES[0];
  const sourceUrl = path => R.repository + '/blob/main/' + path;
  return (
    <section className="section container repro-runtime" id="repro-runtime" aria-labelledby="repro-title">
      <div className="section-head reveal"><span className="label accent">Optional reproducibility runtime</span><span className="rule" /><span className="label">paper2bench-repro</span></div>
      <h2 className="section-title reveal" id="repro-title">A reproducibility <span className="italic-accent">workbench.</span></h2>
      <p className="section-lede reveal">A separate, optional tool for experiments that are fixed before they run and scored outside the code under test. Pick a topic to see what it checks and what it does not. This static walkthrough never connects to a runtime, accepts credentials or dispatches work.</p>
      <div className="repro-workbench reveal">
        <div className="repro-selector" role="group" aria-label="Choose a reproducibility boundary">
          {REPRO_BOUNDARIES.map((item, index) => <button key={item.id} type="button" id={'repro-select-' + item.id} aria-pressed={boundaryId === item.id} aria-controls="repro-panel" className={boundaryId === item.id ? 'repro-choice active' : 'repro-choice'} onClick={() => setBoundaryId(item.id)}><span>{String(index + 1).padStart(2, '0')}</span>{item.title}</button>)}
        </div>
        <article className="repro-panel" id="repro-panel" aria-labelledby="repro-panel-title">
          <div className="demo-heading"><span className="label accent">{selected.tag}</span><span className="evidence-chip">Implementation walkthrough</span></div>
          <h3 id="repro-panel-title">{selected.title}</h3>
          <p className="demo-description">{selected.description}</p>
          <ol className="demo-stages">{selected.steps.map((step, index) => <li key={step}><span>{String(index + 1).padStart(2, '0')}</span>{step}</li>)}</ol>
          <dl className="demo-facts">{selected.facts.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
          <p className="scope-note repro-panel-note">{selected.note}</p>
          <div className="repro-source-links">{selected.sources.map(([label, path]) => <a key={path} className="text-link" href={sourceUrl(path)} target="_blank" rel="noreferrer">{label} ↗</a>)}<a className="text-link" href={sourceUrl(selected.checks)} target="_blank" rel="noreferrer">Inspect checks ↗</a></div>
        </article>
      </div>
      <div className="repro-evidence reveal" aria-labelledby="repro-evidence-title">
        <div className="repro-evidence-intro"><span className="label accent">Selected recorded assets</span><h3 id="repro-evidence-title">Evidence with its scope attached.</h3><p>These records come from earlier tests of this runtime alone, on made-up data. They are separate from the test run and the Adam run above. The comparison over several seeds was inconclusive, and it is shown that way.</p></div>
        <div className="repro-evidence-links">
          <a href="repro/verification-v0.2.json" target="_blank" rel="noreferrer" aria-labelledby="repro-verification-label" aria-describedby="repro-verification-detail"><strong id="repro-verification-label">Runtime verification receipt ↗</strong><span id="repro-verification-detail">Prior standalone core checks; separate test population.</span></a>
          <a href="repro/optimization-v0.2.json" target="_blank" rel="noreferrer" aria-labelledby="repro-optimization-label" aria-describedby="repro-optimization-detail"><strong id="repro-optimization-label">Synthetic optimization report ↗</strong><span id="repro-optimization-detail">Independent feasibility and objective recomputation.</span></a>
          <a href="repro/seeded-study-v0.2.json" target="_blank" rel="noreferrer" aria-labelledby="repro-study-label" aria-describedby="repro-study-detail"><strong id="repro-study-label">Synthetic multi-seed study ↗</strong><span id="repro-study-detail">Every paired trial retained; numerical verdict inconclusive.</span></a>
          <a href="repro/evidence-v0.2.zip" download="paper2bench-repro-selected-evidence-v0.2.zip" aria-labelledby="repro-download-label" aria-describedby="repro-download-detail"><strong id="repro-download-label">Download selected evidence ZIP ↓</strong><span id="repro-download-detail">Sanitized reports and hashes; not a full replay bundle.</span></a>
        </div>
      </div>
      <div className="repro-setup reveal">
        <div><span className="label">From your repository checkout</span><p className="repro-python-note">Use an active Python 3.11+ virtual environment for these commands.</p><Copyable cmd="python -m pip install -e '.[repro]'" /><Copyable cmd="paper2bench-repro --state .paper2bench-repro demo --task knapsack" /></div>
        <div className="repro-guide"><h3>It does not replace the main program.</h3><p>The optional runtime has its own command and its own state folder. Everything else on this page uses <code>paper2bench</code> and works without it.</p><a className="text-link" href={sourceUrl('docs/REPRODUCIBILITY.md')} target="_blank" rel="noreferrer">Read the reproducibility runtime guide ↗</a><a className="text-link" href="repro/manifest.json" target="_blank" rel="noreferrer">Inspect selected asset hashes ↗</a></div>
      </div>
    </section>
  );
}

window.App = App;
window.Nav = Nav;
window.Footer = Footer;
window.Copyable = Copyable;
