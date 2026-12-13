(function () {
  "use strict";

  const data = window.SITE_DATA;
  if (!data) return;

  const activePage = document.body.dataset.page || "about";
  const base = (document.body.dataset.base || ".").replace(/\/+$/, "");

  function withBase(path) {
    if (!path) return path;
    if (path.startsWith("http") || path.startsWith("#") || path.startsWith("mailto:")) {
      return path;
    }
    if (path.startsWith("./")) {
      return `${base}/${path.slice(2)}`;
    }
    return path;
  }

  function renderSidebar() {
    const mount = document.getElementById("sidebar-mount");
    if (!mount) return;

    const navHtml = data.nav
      .map((item) => {
        const isActive = item.id === activePage ? " active" : "";
        const ariaCurrent = item.id === activePage ? ' aria-current="page"' : "";
        return `<a class="nav-link${isActive}" href="${withBase(item.href)}"${ariaCurrent}>${item.label}</a>`;
      })
      .join("");

    const socialsHtml = data.socials
      .map((s) => {
        const href = withBase(s.href);
        const isExternal = href.startsWith("http");
        const attrs = isExternal
          ? ' target="_blank" rel="noopener noreferrer"'
          : ' target="_blank" rel="noopener"';
        return `<a class="icon-btn" href="${href}" title="${s.label}" aria-label="${s.label}"${attrs}>${s.icon}</a>`;
      })
      .join("");

    mount.innerHTML = `
      <div class="identity">
        <a href="${withBase("./index.html")}" aria-label="Home">
          <img class="avatar" src="${withBase(data.profile.avatar)}" alt="${data.profile.name}">
        </a>
      </div>

      <nav class="side-nav" aria-label="Primary navigation">
        ${navHtml}
      </nav>

      <div class="social-row" aria-label="External profiles and CV">
        ${socialsHtml}
      </div>

      <div class="sidebar-footer">
        ${data.profile.copyright} · ${data.profile.location}
      </div>
    `;
  }

  let toastTimer;
  function showToast(msg) {
    let toast = document.getElementById("toast");
    if (!toast) {
      toast = document.createElement("div");
      toast.id = "toast";
      toast.className = "toast";
      toast.setAttribute("role", "status");
      toast.setAttribute("aria-live", "polite");
      document.body.appendChild(toast);
    }
    toast.textContent = msg;
    toast.classList.add("visible");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toast.classList.remove("visible");
    }, 1800);
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function renderPublicationsPage() {
    const listEl = document.getElementById("publications-list");
    const filterEl = document.getElementById("publications-filters");
    if (!listEl) return;

    let currentFilter = "all";

    const filters = [
      { id: "all", label: `All (${data.publications.length})` },
      { id: "llm", label: "LLMs & Agents" },
      { id: "rl", label: "RL & Quality-Diversity" },
      { id: "robotics", label: "Robotics" },
      { id: "affect", label: "Multimodal / Affective" }
    ];

    function drawList() {
      const items =
        currentFilter === "all"
          ? data.publications
          : data.publications.filter((p) => p.tags.includes(currentFilter));

      listEl.innerHTML = items
        .map((pub, idx) => {
          const noteHtml = pub.note
            ? `<span class="pub-note">${pub.note}</span>`
            : "";

          const linksHtml = pub.links
            .map((l) => {
              const isExt = l.href.startsWith("http");
              const attrs = isExt
                ? ' target="_blank" rel="noopener noreferrer"'
                : "";
              return `<a class="chip-link" href="${l.href}"${attrs}>[${l.label}]</a>`;
            })
            .join("");

          return `
            <article class="espresso-row">
              <div class="pub-meta">${pub.year} · ${pub.venue}${noteHtml}</div>
              <h2 class="pub-title">${pub.title}</h2>
              <div class="pub-authors">${pub.authorsHtml}</div>
              <div class="pub-actions">
                ${linksHtml}
                <button type="button" class="chip-link" data-bib-toggle="${idx}" aria-expanded="false">[citation]</button>
              </div>
              <div class="bibtex-box hidden" id="bib-box-${idx}">
                <button type="button" class="copy-btn" data-bib-copy="${idx}">Copy</button>
                <pre>${escapeHtml(pub.bibtex)}</pre>
              </div>
            </article>
          `;
        })
        .join("");

      listEl.querySelectorAll("[data-bib-toggle]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const idx = btn.getAttribute("data-bib-toggle");
          const box = document.getElementById(`bib-box-${idx}`);
          if (!box) return;
          const isHidden = box.classList.toggle("hidden");
          btn.setAttribute("aria-expanded", String(!isHidden));
        });
      });

      listEl.querySelectorAll("[data-bib-copy]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const idx = Number(btn.getAttribute("data-bib-copy"));
          const pub = items[idx];
          if (!pub) return;
          if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(pub.bibtex).then(
              () => showToast("BibTeX copied to clipboard"),
              () => showToast("Copy failed — select text manually")
            );
          } else {
            showToast("Clipboard unavailable");
          }
        });
      });
    }

    if (filterEl) {
      filterEl.innerHTML = filters
        .map(
          (f) =>
            `<button type="button" class="filter-pill${
              f.id === currentFilter ? " active" : ""
            }" data-filter="${f.id}">${f.label}</button>`
        )
        .join("");

      filterEl.querySelectorAll("[data-filter]").forEach((btn) => {
        btn.addEventListener("click", () => {
          currentFilter = btn.getAttribute("data-filter") || "all";
          filterEl
            .querySelectorAll("[data-filter]")
            .forEach((b) =>
              b.classList.toggle("active", b.getAttribute("data-filter") === currentFilter)
            );
          drawList();
        });
      });
    }

    drawList();
  }

  function renderExperiencePage() {
    const el = document.getElementById("experience-list");
    if (!el) return;

    el.innerHTML = data.experience
      .map(
        (item) => `
        <article class="espresso-row timeline-grid">
          <div class="timeline-period${item.current ? " current" : ""}">${item.period}</div>
          <div>
            <h2 class="timeline-title">${item.title}</h2>
            <div class="timeline-sub">${item.sub}</div>
            <p class="timeline-desc">${item.descHtml}</p>
          </div>
        </article>
      `
      )
      .join("");
  }

  function renderProjectsPage() {
    const el = document.getElementById("projects-grid");
    if (!el) return;

    el.innerHTML = data.projects
      .map((proj) => {
        const href = withBase(proj.href);
        const isExt = href.startsWith("http");
        const attrs = isExt ? ' target="_blank" rel="noopener noreferrer"' : "";
        const arrow = isExt ? "↗" : "→";
        return `
        <a class="project-card" href="${href}"${attrs}>
          <div class="project-thumb-wrap">
            <img class="project-thumb" src="${withBase(proj.img)}" alt="${proj.title}" loading="lazy">
          </div>
          <div class="project-body">
            <span class="project-tag">${proj.tag}</span>
            <h2 class="project-title">
              <span>${proj.title}</span>
              <span aria-hidden="true">${arrow}</span>
            </h2>
            <p class="project-desc">${proj.desc}</p>
          </div>
        </a>
      `;
      })
      .join("");
  }

  function initCodeCopyButtons() {
    document.querySelectorAll("[data-copy-code]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const wrap = btn.closest(".code-wrap");
        const codeEl = wrap ? wrap.querySelector("pre code") || wrap.querySelector("pre") : null;
        if (!codeEl) return;
        const text = codeEl.textContent || "";
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).then(
            () => showToast("Code copied to clipboard"),
            () => showToast("Copy failed — select code manually")
          );
        } else {
          showToast("Clipboard unavailable");
        }
      });
    });
  }

  function renderWritingPage() {
    const postsEl = document.getElementById("writing-posts");
    const guidesEl = document.getElementById("writing-guides");
    const linksEl = document.getElementById("writing-links");
    if (postsEl) {
      postsEl.innerHTML = data.writing.posts
        .map((post) => {
          const href = withBase(post.href);
          const attrs = post.external
            ? ' target="_blank" rel="noopener noreferrer"'
            : "";
          const arrow = post.external ? " ↗" : " →";
          return `
            <a class="writing-link-row" href="${href}"${attrs}>
              <span class="writing-link-title">${post.title}${arrow}</span>
              <span class="writing-link-meta">${post.meta}</span>
            </a>
          `;
        })
        .join("");
    }
    if (guidesEl && data.writing.guides) {
      guidesEl.innerHTML = data.writing.guides
        .map(
          (guide) => `
          <a class="writing-link-row" href="${withBase(guide.href)}" target="_blank" rel="noopener noreferrer">
            <span class="writing-link-title">${guide.title} ↗</span>
            <span class="writing-link-meta">${guide.meta}</span>
          </a>
        `
        )
        .join("");
    }
    if (linksEl) {
      linksEl.innerHTML = data.writing.links
        .map(
          (link) => `
          <a class="writing-link-row" href="${link.href}" target="_blank" rel="noopener noreferrer">
            <span class="writing-link-title">${link.title} ↗</span>
            <span class="writing-link-meta">${link.meta}</span>
          </a>
        `
        )
        .join("");
    }
  }

  function renderMobileChrome() {
    if (document.getElementById("mobile-header")) return;

    const navHtml = data.nav
      .map((item) => {
        const isActive = item.id === activePage ? " active" : "";
        const ariaCurrent = item.id === activePage ? ' aria-current="page"' : "";
        return `<a class="mobile-nav-link${isActive}" href="${withBase(item.href)}"${ariaCurrent}>${item.label}</a>`;
      })
      .join("");

    const socialsHtml = data.socials
      .map((s) => {
        const href = withBase(s.href);
        const isExternal = href.startsWith("http");
        const attrs = isExternal
          ? ' target="_blank" rel="noopener noreferrer"'
          : ' target="_blank" rel="noopener"';
        return `<a class="icon-btn" href="${href}" title="${s.label}" aria-label="${s.label}"${attrs}>${s.icon}</a>`;
      })
      .join("");

    const brandHtml =
      activePage === "about"
        ? `<a class="mobile-brand" href="${withBase("./index.html")}" aria-label="Home"><span class="mobile-brand-mono">NR</span></a>`
        : `<a class="mobile-brand" href="${withBase("./index.html")}"><img class="mobile-brand-avatar" src="${withBase(data.profile.avatar)}" alt="${data.profile.name}"><span>${data.profile.name}</span></a>`;

    const menuSvg =
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><line x1="4" y1="7" x2="20" y2="7"/><line x1="4" y1="12" x2="20" y2="12"/><line x1="4" y1="17" x2="20" y2="17"/></svg>';
    const closeSvg =
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><line x1="6" y1="6" x2="18" y2="18"/><line x1="18" y1="6" x2="6" y2="18"/></svg>';

    const header = document.createElement("header");
    header.className = "mobile-header";
    header.id = "mobile-header";
    header.innerHTML = `
      <div class="mobile-header-bar">
        ${brandHtml}
        <button type="button" class="mobile-menu-btn" id="mobile-menu-btn" aria-expanded="false" aria-controls="mobile-drawer" aria-label="Open navigation menu">
          ${menuSvg}
        </button>
      </div>
      <div class="mobile-drawer" id="mobile-drawer" hidden>
        <nav class="mobile-drawer-nav" aria-label="Mobile navigation">
          ${navHtml}
        </nav>
        <div class="mobile-social-row" aria-label="External profiles and CV">
          ${socialsHtml}
        </div>
      </div>
    `;

    document.body.insertBefore(header, document.body.firstChild);

    const footer = document.createElement("footer");
    footer.className = "mobile-footer";
    footer.innerHTML = `
      ${activePage !== "about" ? `<div class="mobile-social-row mobile-footer-socials" aria-label="External profiles and CV">${socialsHtml}</div>` : ""}
      <div class="mobile-footer-copy">${data.profile.copyright} · ${data.profile.location}</div>
    `;
    const shell = document.querySelector(".site-shell");
    if (shell && shell.parentNode) {
      shell.parentNode.insertBefore(footer, shell.nextSibling);
    } else {
      document.body.appendChild(footer);
    }

    const menuBtn = document.getElementById("mobile-menu-btn");
    const drawer = document.getElementById("mobile-drawer");
    if (!menuBtn || !drawer) return;

    function setOpen(open) {
      drawer.hidden = !open;
      menuBtn.setAttribute("aria-expanded", String(open));
      menuBtn.setAttribute("aria-label", open ? "Close navigation menu" : "Open navigation menu");
      menuBtn.innerHTML = open ? closeSvg : menuSvg;
    }

    menuBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      setOpen(drawer.hidden);
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !drawer.hidden) {
        setOpen(false);
        menuBtn.focus();
      }
    });

    document.addEventListener("click", (e) => {
      if (!drawer.hidden && !header.contains(e.target)) {
        setOpen(false);
      }
    });
  }

  function alignDividers() {
    const socialRow = document.querySelector(".sidebar .social-row");
    const interestsBlock = document.querySelector(".interests-block");
    const mainContent = document.querySelector(".main-content");
    if (!socialRow || !interestsBlock || !mainContent) return;

    socialRow.style.marginTop = "";
    interestsBlock.style.marginTop = "";
    mainContent.style.paddingTop = "";

    if (window.innerWidth < 860) return;

    const leftTop = socialRow.getBoundingClientRect().top;
    const rightTop = interestsBlock.getBoundingClientRect().top;
    const diff = rightTop - leftTop;

    if (diff > 0.5) {
      socialRow.style.marginTop = `${diff}px`;
    } else if (diff < -0.5) {
      mainContent.style.paddingTop = `${-diff}px`;
    }
  }

  renderSidebar();
  renderMobileChrome();
  renderPublicationsPage();
  renderExperiencePage();
  renderProjectsPage();
  renderWritingPage();
  initCodeCopyButtons();
  alignDividers();
  window.addEventListener("load", alignDividers);
  window.addEventListener("resize", alignDividers);
})();
