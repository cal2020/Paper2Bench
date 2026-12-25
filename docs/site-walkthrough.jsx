// Walkthrough: one paper, three stages.
//
// On a wide and tall screen one drawing stays in place and moves on as the page
// scrolls past it. Everywhere else (phones, short windows, reduced motion,
// paper) the same three stages follow each other, each shown in full.
// site-examples.css decides which of the two is visible.

const WSTAGES = [
  {
    n: 1,
    label: 'Drop the paper',
    desc: 'Pass a local PDF, or let paper2bench search arXiv by title. One LLM read decomposes the paper.',
  },
  {
    n: 2,
    label: 'Decompose the science',
    desc: 'A 3-level problem tree: root question → research questions → concrete experiments with dataset, model, metric, and a back-reference to the figure or table.',
  },
  {
    n: 3,
    label: 'Render the briefs',
    desc: 'instruction.txt is what the agent literally reads. instruction_gt.txt appends a generated reference plan for curator review. The example illustrates authoring output; conclusion scoring does not validate the scientific method.',
  },
];

const stageNumber = (n) => String(n).padStart(2, '0');

// ---------- Pieces that both layouts share ----------
function WalkPaperCard({ paper }) {
  return (
    <div className="walk-paper">
      <svg width="40" height="50" viewBox="0 0 80 100" aria-hidden="true">
        <path d="M 1 1 L 56 1 L 79 24 L 79 99 L 1 99 z" fill="var(--surface)" stroke="var(--fg)" strokeWidth="2" strokeLinejoin="round" />
        <path d="M 56 1 L 79 24 L 56 24 z" fill="var(--surface-2)" stroke="var(--fg)" strokeWidth="2" strokeLinejoin="round" />
        <path d="M 14 40 H 62 M 14 49 H 66 M 14 58 H 52" stroke="var(--rule-strong)" strokeWidth="3" />
        <rect x="14" y="70" width="34" height="14" rx="2" fill="var(--accent)" />
      </svg>
      <div>
        <div className="walk-paper-name">{paper.id}.pdf</div>
        <div className="walk-paper-by">{paper.authors} · {paper.year}</div>
      </div>
    </div>
  );
}

function WalkFiles({ diff }) {
  return (
    <div className="walk-files">
      <div className="walk-file">
        <span className="walk-kind">Agent brief</span>
        <strong>instruction.txt</strong>
        <span className="walk-file-note">{diff.sharedLines} lines: question, models, data, limits</span>
      </div>
      <div className="walk-file gt">
        <span className="walk-kind">+ Evaluator only</span>
        <strong>instruction_gt.txt</strong>
        <span className="walk-file-note">The same {diff.sharedLines} lines, then {diff.addedLines} of reference plan</span>
      </div>
    </div>
  );
}

// ---------- Wide layout: the drawing that stays in place ----------
// Lines from one row of boxes to the next. The x values are percentages of the
// row, so the lines meet the boxes at any width without measuring them.
function WalkLines({ tier, lines }) {
  return (
    <svg className={`walk-lines walk-tier t${tier}`} viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
      {lines.map(([from, to, accent], i) => (
        <path key={i} className={accent ? 'accent' : undefined} vectorEffect="non-scaling-stroke"
          d={`M ${from} 0 C ${from} 55, ${to} 45, ${to} 100`} />
      ))}
    </svg>
  );
}

function WalkNote({ tier, title, children }) {
  return (
    <div className={`walk-note walk-tier t${tier}`}>
      <span className="walk-kind">{title}</span>
      <p>{children}</p>
    </div>
  );
}

function WalkDrawing({ paper, step }) {
  const { tree, diff } = paper;
  const columns = { gridTemplateColumns: `repeat(${tree.rqs.length}, minmax(0, 1fr))` };
  const rqX = tree.rqs.map((rq, i) => (i + 0.5) / tree.rqs.length * 100);
  const leafX = tree.rqs.map((rq, i) => rq.leaves.map((leaf, j) => (i + (j + 0.5) / rq.leaves.length) / tree.rqs.length * 100));
  return (
    <div className="walk-canvas" data-step={step}>
      <div className="walk-top"><WalkPaperCard paper={paper} /></div>
      <p className="walk-top-title">{paper.longTitle}</p>
      <div className="walk-rows">
        <WalkLines tier={1} lines={[[50, 50]]} />
        <WalkNote tier={1} title="Root">The paper's central question, extracted from the abstract and introduction.</WalkNote>
        <div className="walk-node root walk-tier t1"><strong>{tree.root}</strong></div>

        <WalkLines tier={2} lines={rqX.map(x => [50, x])} />
        <WalkNote tier={2} title="Research questions">What the paper investigates, usually 2–4 per paper.</WalkNote>
        <div className="walk-nodes walk-tier t2" style={columns}>
          {tree.rqs.map(rq => (
            <div className="walk-node" key={rq.label}><span className="walk-kind">{rq.label}</span><strong>{rq.desc}</strong></div>
          ))}
        </div>

        <WalkLines tier={3} lines={leafX.flatMap((xs, i) => xs.map(x => [rqX[i], x]))} />
        <WalkNote tier={3} title="Experiments">Each keeps its dataset, model, metric and source figure or table.</WalkNote>
        <div className="walk-nodes walk-tier t3" style={columns}>
          {tree.rqs.map(rq => (
            <div className="walk-nodes" key={rq.label} style={{ gridTemplateColumns: `repeat(${rq.leaves.length}, minmax(0, 1fr))` }}>
              {rq.leaves.map(leaf => (
                <div className="walk-node leaf" key={leaf.label}><strong>{leaf.label}</strong><span className="walk-metric">{leaf.metric}</span></div>
              ))}
            </div>
          ))}
        </div>

        <WalkLines tier={4} lines={leafX.flat().flatMap(x => [[x, 25], [x, 75, true]])} />
        <WalkNote tier={4} title="Briefs">Two drafts. The agent never receives the second one.</WalkNote>
        <div className="walk-tier t4"><WalkFiles diff={diff} /></div>
      </div>
    </div>
  );
}

// ---------- Stacked layout: every stage in full ----------
function WalkTreeList({ tree }) {
  return (
    <div className="walk-tree">
      <div className="walk-tree-root"><span className="walk-kind">Root</span><p>{tree.question}</p></div>
      <ul className="walk-tree-rqs">
        {tree.rqs.map(rq => (
          <li key={rq.label}>
            <span className="walk-kind">{rq.label}</span>
            <p>{rq.question}</p>
            <ul>
              {rq.leaves.map(leaf => (
                <li key={leaf.label}>
                  <span className="walk-kind">Experiment</span>
                  <p>{leaf.task}</p>
                  <dl>
                    {[['Data', leaf.dataset], ['Model', leaf.method], ['Metric', leaf.measure], ['Source', leaf.source]].map(([name, value]) => (
                      <div key={name}><dt>{name}</dt><dd>{value}</dd></div>
                    ))}
                  </dl>
                </li>
              ))}
            </ul>
          </li>
        ))}
      </ul>
    </div>
  );
}

function WalkStack({ paper, headings }) {
  return (
    <ol className="walk-stack">
      {WSTAGES.map((stage, i) => (
        <li key={stage.n} className="walk-part">
          <span className="walk-part-n" aria-hidden="true">{stageNumber(stage.n)}</span>
          <h3 tabIndex={-1} ref={el => { headings.current[i] = el; }}>{stage.label}</h3>
          <p className="walk-part-text">{stage.desc}</p>
          {i === 0 && <div className="walk-part-paper"><WalkPaperCard paper={paper} /><p>{paper.longTitle}</p></div>}
          {i === 1 && <WalkTreeList tree={paper.tree} />}
          {i === 2 && <WalkFiles diff={paper.diff} />}
        </li>
      ))}
    </ol>
  );
}

// ---------- The section ----------
function Walkthrough({ paper: paperProp }) {
  const paper = paperProp || (window.P2B_DATA && window.P2B_DATA.current);
  const [step, setStep] = React.useState(0); // 0 / 1 / 2
  const walkRef = React.useRef(null);
  const pinRef = React.useRef(null);
  const headings = React.useRef([]);

  // Where the page is while the drawing stays in place, or null when the
  // stages are stacked and there is nothing to follow.
  const pinned = () => {
    const style = getComputedStyle(pinRef.current);
    if (style.position !== 'sticky') return null;
    const box = walkRef.current.getBoundingClientRect();
    return { start: window.scrollY + box.top - parseFloat(style.top), room: box.height - pinRef.current.offsetHeight };
  };

  // The stage follows the page's own scroll position. Nothing here takes over
  // the wheel, the keys or touch, so every way of scrolling works.
  React.useEffect(() => {
    let frame = 0;
    const follow = () => {
      frame = 0;
      const place = pinned();
      if (!place) return;
      const done = (window.scrollY - place.start) / place.room;
      setStep(Math.max(0, Math.min(2, Math.floor(done * 3))));
    };
    const schedule = () => { if (!frame) frame = requestAnimationFrame(follow); };
    schedule();
    window.addEventListener('scroll', schedule, { passive: true });
    window.addEventListener('resize', schedule);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener('scroll', schedule);
      window.removeEventListener('resize', schedule);
    };
  }, []);

  const goTo = (i) => {
    const place = pinned();
    if (place) {
      window.scrollTo({ top: place.start + place.room * (i + 0.3) / 3 });
      return;
    }
    setStep(i);
    headings.current[i].parentElement.scrollIntoView({ block: 'start' });
    headings.current[i].focus({ preventScroll: true });
  };

  const current = WSTAGES[step];

  return (
    <React.Fragment>
      <h2 className="section-title reveal">One paper, <span className="italic-accent">three stages.</span></h2>
      <p className="section-lede reveal">
        From a PDF to a brief for the agent and a reference plan for the evaluator. Shown here: the {paper.title} draft. It is illustrative and was not validated. Its numbers are what the draft says the paper reports.
      </p>
      <div className="walk" ref={walkRef}>
        <div className="walk-pin" ref={pinRef}>
          <div className="walk-stages-bar" role="group" aria-label="Go to a stage">
            {WSTAGES.map((stage, i) => (
              <button
                key={stage.n}
                type="button"
                onClick={() => goTo(i)}
                aria-current={step === i ? 'step' : undefined}
                className={`walk-stage-dot ${step === i ? 'active' : ''} ${step > i ? 'past' : ''}`}
              >
                <span className="dot" aria-hidden="true" />
                <span className="dot-label"><span className="n">{stageNumber(stage.n)}</span> {stage.label}</span>
              </button>
            ))}
          </div>
          <WalkDrawing paper={paper} step={step} />
          <div className="walk-stage-card" aria-live="polite">
            <div className="walk-stage-card-inner" key={current.n /* re-mount for fade */}>
              <span className="label accent">Stage {current.n} / 3 · {current.label}</span>
              <p>{current.desc}</p>
            </div>
          </div>
        </div>
        <WalkStack paper={paper} headings={headings} />
      </div>
    </React.Fragment>
  );
}

window.Walkthrough = Walkthrough;
