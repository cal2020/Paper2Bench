// The draft check, shown with recorded output. Renders nothing until its record exists.

function CheckerDemo() {
  return window.P2B_CHECKER_DEMO ? <section className="section container" id="draft-check" /> : null;
}

window.CheckerDemo = CheckerDemo;
