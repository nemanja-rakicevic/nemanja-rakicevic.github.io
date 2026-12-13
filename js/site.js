(function () {
  "use strict";

  const data = window.SITE_DATA;
  if (!data) return;

  const activePage = document.body.dataset.page || "about";
  const base = (document.body.dataset.base || ".").replace(/\/+$/, "");

  function withBase(path) {
    if (!path) return path;
    if (/^(?:https?:\/\/|#|mailto:)/i.test(path)) {
      return path;
    }
    if (path.startsWith("./")) {
      return `${base}/${path.slice(2)}`;
    }
    return path;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function externalAttrs(href) {
    return /^https?:\/\//i.test(href)
      ? ' target="_blank" rel="noopener noreferrer"'
      : ' target="_blank" rel="noopener"';
  }

  function buildNavHtml(linkClass) {
    return data.nav
      .map((item) => {
        const isActive = item.id === activePage ? " active" : "";
        const ariaCurrent = item.id === activePage ? ' aria-current="page"' : "";
        return `<a class="${linkClass}${isActive}" href="${escapeHtml(withBase(item.href))}"${ariaCurrent}>${escapeHtml(item.label)}</a>`;
      })
      .join("");
  }

  function buildSocialsHtml() {
    return data.socials
      .map((s) => {
        const href = withBase(s.href);
        const label = escapeHtml(s.label);
        return `<a class="icon-btn" href="${escapeHtml(href)}" title="${label}" aria-label="${label}"${externalAttrs(href)}>${s.icon}</a>`;
      })
      .join("");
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

  function legacyCopyText(text) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.top = "-9999px";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch (_) {
      ok = false;
    }
    document.body.removeChild(ta);
    return ok;
  }

  function copyText(text, successMsg) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(
        () => showToast(successMsg),
        () => {
          showToast(legacyCopyText(text) ? successMsg : "Copy failed — select text manually");
        }
      );
      return;
    }
    showToast(legacyCopyText(text) ? successMsg : "Copy failed — select text manually");
  }

  const SUN_SVG =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>';
  const MOON_SVG =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';

  function getTheme() {
    if (document.documentElement.getAttribute("data-theme") === "light") {
      return "light";
    }
    try {
      if (window.localStorage.getItem("theme") === "light") return "light";
    } catch (_) {
      // localStorage may be unavailable under strict privacy settings
    }
    return "dark";
  }

  function buildThemeToggleHtml() {
    const isLight = getTheme() === "light";
    const label = isLight ? "Switch to dark theme" : "Switch to light theme";
    const icon = isLight ? MOON_SVG : SUN_SVG;
    return `<button type="button" class="theme-toggle" data-theme-toggle aria-label="${label}" title="${label}" aria-pressed="${isLight}">${icon}</button>`;
  }

  function applyTheme(theme, persist) {
    const next = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    if (persist) {
      try {
        window.localStorage.setItem("theme", next);
      } catch (_) {
        // Ignore storage write errors cleanly
      }
    }
    const isLight = next === "light";
    const label = isLight ? "Switch to dark theme" : "Switch to light theme";
    const icon = isLight ? MOON_SVG : SUN_SVG;
    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.setAttribute("aria-label", label);
      btn.setAttribute("title", label);
      btn.setAttribute("aria-pressed", String(isLight));
      btn.innerHTML = icon;
    });
  }

  function initThemeToggles() {
    applyTheme(getTheme(), false);
    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        applyTheme(getTheme() === "light" ? "dark" : "light", true);
      });
    });
  }

  function renderSidebar() {
    const mount = document.getElementById("sidebar-mount");
    if (!mount) return;

    const nameEsc = escapeHtml(data.profile.name);

    mount.innerHTML = `
      <div class="identity">
        <a href="${escapeHtml(withBase("./index.html"))}" aria-label="Home">
          <img class="avatar" src="${escapeHtml(withBase(data.profile.avatar))}" alt="${nameEsc}" width="210" height="210">
        </a>
      </div>

      <nav class="side-nav" aria-label="Primary navigation">
        ${buildNavHtml("nav-link")}
      </nav>

      <div class="social-row" aria-label="External profiles and CV">
        ${buildSocialsHtml()}
      </div>

      <div class="sidebar-footer">
        <span>${escapeHtml(data.profile.copyright)} · ${escapeHtml(data.profile.location)}</span>
        ${buildThemeToggleHtml()}
      </div>
    `;
  }

  function renderPublicationsPage() {
    const listEl = document.getElementById("publications-list");
    const filterEl = document.getElementById("publications-filters");
    if (!listEl) return;

    let currentFilter = "all";
    let currentItems = data.publications;

    const filters = [
      { id: "all", label: `All (${data.publications.length})` },
      { id: "llm", label: "LLMs & Agents" },
      { id: "rl", label: "RL & Quality-Diversity" },
      { id: "robotics", label: "Robotics" },
      { id: "affect", label: "Multimodal / Affective" }
    ];

    function drawList() {
      currentItems =
        currentFilter === "all"
          ? data.publications
          : data.publications.filter((p) => p.tags.includes(currentFilter));

      listEl.innerHTML = currentItems
        .map((pub, idx) => {
          const noteHtml = pub.note
            ? `<span class="pub-note">${escapeHtml(pub.note)}</span>`
            : "";

          const linksHtml = pub.links
            .map((l) => {
              const href = withBase(l.href);
              const attrs = /^https?:\/\//i.test(href)
                ? ' target="_blank" rel="noopener noreferrer"'
                : "";
              return `<a class="chip-link" href="${escapeHtml(href)}"${attrs}>[${escapeHtml(l.label)}]</a>`;
            })
            .join("");

          return `
            <article class="espresso-row">
              <div class="pub-meta">${escapeHtml(pub.year)} · ${escapeHtml(pub.venue)}${noteHtml}</div>
              <h2 class="pub-title">${escapeHtml(pub.title)}</h2>
              <div class="pub-authors">${pub.authorsHtml}</div>
              <div class="pub-actions">
                ${linksHtml}
                <button type="button" class="chip-link" data-bib-toggle="${idx}" aria-expanded="false" aria-controls="bib-box-${idx}">[citation]</button>
              </div>
              <div class="bibtex-box hidden" id="bib-box-${idx}">
                <button type="button" class="copy-btn" data-bib-copy="${idx}">Copy</button>
                <pre>${escapeHtml(pub.bibtex)}</pre>
              </div>
            </article>
          `;
        })
        .join("");
    }

    listEl.addEventListener("click", (e) => {
      const toggleBtn = e.target.closest("[data-bib-toggle]");
      if (toggleBtn) {
        const idx = toggleBtn.getAttribute("data-bib-toggle");
        const box = document.getElementById(`bib-box-${idx}`);
        if (!box) return;
        const isHidden = box.classList.toggle("hidden");
        toggleBtn.setAttribute("aria-expanded", String(!isHidden));
        return;
      }

      const copyBtn = e.target.closest("[data-bib-copy]");
      if (copyBtn) {
        const idx = Number(copyBtn.getAttribute("data-bib-copy"));
        const pub = currentItems[idx];
        if (!pub) return;
        copyText(pub.bibtex, "BibTeX copied to clipboard");
      }
    });

    if (filterEl) {
      filterEl.innerHTML = filters
        .map(
          (f) =>
            `<button type="button" class="filter-pill${
              f.id === currentFilter ? " active" : ""
            }" data-filter="${escapeHtml(f.id)}" aria-pressed="${f.id === currentFilter ? "true" : "false"}">${escapeHtml(f.label)}</button>`
        )
        .join("");

      filterEl.addEventListener("click", (e) => {
        const btn = e.target.closest("[data-filter]");
        if (!btn) return;
        currentFilter = btn.getAttribute("data-filter") || "all";
        filterEl.querySelectorAll("[data-filter]").forEach((b) => {
          const active = b.getAttribute("data-filter") === currentFilter;
          b.classList.toggle("active", active);
          b.setAttribute("aria-pressed", String(active));
        });
        drawList();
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
          <div class="timeline-period${item.current ? " current" : ""}">${escapeHtml(item.period)}</div>
          <div>
            <h2 class="timeline-title">${escapeHtml(item.title)}</h2>
            <div class="timeline-sub">${escapeHtml(item.sub)}</div>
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
        const isExt = /^https?:\/\//i.test(href);
        const attrs = isExt ? ' target="_blank" rel="noopener noreferrer"' : "";
        const arrow = isExt ? "↗" : "→";
        const titleEsc = escapeHtml(proj.title);
        return `
        <a class="project-card" href="${escapeHtml(href)}"${attrs}>
          <div class="project-thumb-wrap">
            <img class="project-thumb" src="${escapeHtml(withBase(proj.img))}" alt="${titleEsc}" loading="lazy">
          </div>
          <div class="project-body">
            <span class="project-tag">${escapeHtml(proj.tag)}</span>
            <h2 class="project-title">
              <span>${titleEsc}</span>
              <span aria-hidden="true">${arrow}</span>
            </h2>
            <p class="project-desc">${escapeHtml(proj.desc)}</p>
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
        copyText(codeEl.textContent || "", "Code copied to clipboard");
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
            <a class="writing-link-row" href="${escapeHtml(href)}"${attrs}>
              <span class="writing-link-title">${escapeHtml(post.title)}${arrow}</span>
              <span class="writing-link-meta">${escapeHtml(post.meta)}</span>
            </a>
          `;
        })
        .join("");
    }
    if (guidesEl && data.writing.guides) {
      guidesEl.innerHTML = data.writing.guides
        .map(
          (guide) => `
          <a class="writing-link-row" href="${escapeHtml(withBase(guide.href))}" target="_blank" rel="noopener noreferrer">
            <span class="writing-link-title">${escapeHtml(guide.title)} ↗</span>
            <span class="writing-link-meta">${escapeHtml(guide.meta)}</span>
          </a>
        `
        )
        .join("");
    }
    if (linksEl) {
      linksEl.innerHTML = data.writing.links
        .map((link) => {
          const href = withBase(link.href);
          return `
          <a class="writing-link-row" href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer">
            <span class="writing-link-title">${escapeHtml(link.title)} ↗</span>
            <span class="writing-link-meta">${escapeHtml(link.meta)}</span>
          </a>
        `;
        })
        .join("");
    }
  }

  function renderMobileChrome() {
    if (document.getElementById("mobile-header")) return;

    const navHtml = buildNavHtml("mobile-nav-link");
    const socialsHtml = buildSocialsHtml();
    const nameEsc = escapeHtml(data.profile.name);

    const brandHtml =
      activePage === "about"
        ? `<a class="mobile-brand" href="${escapeHtml(withBase("./index.html"))}" aria-label="Home"><span class="mobile-brand-mono">NR</span></a>`
        : `<a class="mobile-brand" href="${escapeHtml(withBase("./index.html"))}"><img class="mobile-brand-avatar" src="${escapeHtml(withBase(data.profile.avatar))}" alt="${nameEsc}" width="30" height="30"><span>${nameEsc}</span></a>`;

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
        <div class="mobile-header-actions">
          ${buildThemeToggleHtml()}
          <button type="button" class="mobile-menu-btn" id="mobile-menu-btn" aria-expanded="false" aria-controls="mobile-drawer" aria-label="Open navigation menu">
            ${menuSvg}
          </button>
        </div>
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
      <div class="mobile-footer-copy">${escapeHtml(data.profile.copyright)} · ${escapeHtml(data.profile.location)}</div>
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

    drawer.addEventListener("click", (e) => {
      if (e.target.closest("a")) {
        setOpen(false);
      }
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

    if (window.matchMedia) {
      const desktopMql = window.matchMedia("(min-width: 860px)");
      const handleBreakpoint = (e) => {
        if (e.matches && !drawer.hidden) {
          setOpen(false);
        }
      };
      if (desktopMql.addEventListener) {
        desktopMql.addEventListener("change", handleBreakpoint);
      } else if (desktopMql.addListener) {
        desktopMql.addListener(handleBreakpoint);
      }
    }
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

  let alignRaf = 0;
  function scheduleAlignDividers() {
    if (alignRaf) cancelAnimationFrame(alignRaf);
    alignRaf = requestAnimationFrame(() => {
      alignRaf = 0;
      alignDividers();
    });
  }

  renderSidebar();
  renderMobileChrome();
  initThemeToggles();
  renderPublicationsPage();
  renderExperiencePage();
  renderProjectsPage();
  renderWritingPage();
  initCodeCopyButtons();
  alignDividers();
  window.addEventListener("load", alignDividers);
  window.addEventListener("resize", scheduleAlignDividers);
})();
