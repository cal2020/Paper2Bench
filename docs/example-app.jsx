// Example detail page. example.html reads ?paper=<id> and passes the paper it
// found. Without one the page says so and lists the five drafts.

function PaperLinks({ papers }) {
  return (
    <div className="example-other-list">
      {papers.map(p => (
        <a key={p.id} href={`example.html?paper=${p.id}`} className="example-other-link">
          <span className="example-other-title">{p.title}</span>
          <span className="example-other-meta">{p.authors} · {p.year} · {p.field}</span>
        </a>
      ))}
    </div>
  );
}

function ExampleHeader({ paper }) {
  return (
    <header className="example-header container">
      <div className="example-crumb">
        <a href="index.html#examples">← Back to the five drafts</a>
      </div>
      <div className="example-header-grid">
        <div>
          <h1 className="example-h1 reveal">{paper.title}</h1>
          <p className="example-subtitle reveal">{paper.longTitle}</p>
          <div className="example-meta reveal" data-delay="1">
            <span>{paper.authors}</span>
            <span className="dot-sep" aria-hidden="true">·</span>
            <span>{paper.year}</span>
            <span className="dot-sep" aria-hidden="true">·</span>
            <span>{paper.field}</span>
          </div>
        </div>
        <div className="example-rq-card reveal" data-delay="1">
          <span className="label accent">Research question</span>
          <p>“{paper.rq}”</p>
        </div>
      </div>
      <p className="scope-note draft-banner"><strong>Illustrative paper draft.</strong> It comes from the original project and has not been validated as a reproduction of the published paper. A person still has to check its model names, data loaders, assumptions and reference plan against the paper.</p>
    </header>
  );
}

function ExampleFiles({ paper }) {
  const base = `examples/${paper.id}/`;
  return (
    <div className="example-files reveal">
      <span className="label">The recorded files, as they were written</span>
      <ul>
        {[['instruction.txt', "the agent's brief"], ['instruction_gt.txt', 'brief plus reference plan'], ['task_config.yaml', 'models, data and limits'], ['tree.json', 'the full problem tree']].map(([name, what]) => (
          <li key={name}><a href={base + name}>{name}</a><span>{what}</span></li>
        ))}
        <li><a href={base + 'bundle.zip'} download={`${paper.id}-draft.zip`}>Download all four (.zip)</a><span>the same files in one archive</span></li>
      </ul>
    </div>
  );
}

function ExampleApp({ paper }) {
  return (
    <React.Fragment>
      <window.Nav />
      <main className="example-page">
        <ExampleHeader paper={paper} />

        <section className="section walkthrough-section container" id="walkthrough">
          <window.Walkthrough paper={paper} />
        </section>

        <section className="section container" id="diff">
          <div className="section-head reveal">
            <span className="label accent">The agent brief and the reference plan</span>
            <span className="rule" />
            <span className="label">{paper.title} · illustrative draft</span>
          </div>
          <h2 className="section-title reveal">
            What the <span className="italic-accent">agent</span> sees vs what the <span className="italic-accent">evaluator</span> sees.
          </h2>
          <p className="section-lede reveal" data-delay="1">
            <code>instruction_gt.txt</code> is <code>instruction.txt</code> with a generated reference plan added for review. The agent never gets the added part. <code>paper2bench verify</code> scores how similar the conclusions are. That score does not show that an experiment ran or followed the paper’s method.
          </p>
          <div className="reveal" data-delay="2">
            <window.FullDiff paper={paper} />
          </div>
          <ExampleFiles paper={paper} />
        </section>

        <section className="section container" aria-labelledby="other-papers">
          <div className="example-actions reveal">
            <a href="index.html#examples" className="example-action-btn">
              ← Back to the five drafts
            </a>
            <div className="example-other">
              <h2 className="label" id="other-papers">Other papers</h2>
              <PaperLinks papers={window.P2B_DATA.papers.filter(p => p.id !== paper.id)} />
            </div>
          </div>
        </section>
      </main>
      <window.Footer />
    </React.Fragment>
  );
}

// No ?paper= value, or one that names none of the drafts.
function ExampleIndex({ asked }) {
  return (
    <React.Fragment>
      <window.Nav />
      <main className="example-page">
        <section className="example-header container">
          <div className="example-crumb">
            <a href="index.html#examples">← Back to the five drafts</a>
          </div>
          <h1 className="example-h1">{asked ? 'No such draft.' : 'Five paper drafts.'}</h1>
          <p className="example-subtitle">{asked ? <React.Fragment>This site has no paper called <code>{asked.slice(0, 80)}</code>. These are the ones it has:</React.Fragment> : 'Choose a paper to see its problem tree, its brief and its reference plan.'}</p>
          <p className="scope-note draft-banner"><strong>Illustrative paper drafts.</strong> None of them has been validated as a reproduction of the published paper.</p>
          <PaperLinks papers={window.P2B_DATA.papers} />
        </section>
      </main>
      <window.Footer />
    </React.Fragment>
  );
}

window.ExampleApp = ExampleApp;
window.ExampleIndex = ExampleIndex;
