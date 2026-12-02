const sheet = document.querySelector('.sheet');
const sectionNav = document.querySelector('#sections');
const toggle = document.querySelector('.rail button');
const header = document.querySelector('.topbar');
const links = [...document.querySelectorAll('.rail a')];
const sections = links.map(link => document.querySelector(link.hash));
const mobile = window.matchMedia('(max-width: 740px)');

function setClosed(closed) {
  sheet.classList.toggle('closed', closed);
  sectionNav.inert = closed;
  toggle.textContent = closed ? '›' : '‹';
  toggle.setAttribute('aria-expanded', String(!closed));
  toggle.setAttribute('aria-label', (closed ? 'Expand' : 'Collapse') + ' section navigation');
}

function markSection() {
  const offset = header.getBoundingClientRect().height + (mobile.matches ? 52 : 24);
  let current = sections[0];
  for (const section of sections) {
    if (section.getBoundingClientRect().top <= offset) current = section;
  }
  if (Math.ceil(window.scrollY + window.innerHeight) >= document.documentElement.scrollHeight) current = sections.at(-1);
  for (const link of links) {
    if (link.hash === '#' + current.id) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
}

setClosed(mobile.matches);
toggle.addEventListener('click', () => setClosed(!sheet.classList.contains('closed')));
for (const link of links) link.addEventListener('click', () => { if (mobile.matches) setClosed(true); });
mobile.addEventListener('change', () => setClosed(mobile.matches));
new ResizeObserver(() => {
  document.documentElement.style.setProperty('--mast-height', header.offsetHeight + 'px');
  markSection();
}).observe(header);
window.addEventListener('scroll', markSection, { passive: true });
markSection();
