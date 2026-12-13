window.SITE_DATA = {
  profile: {
    name: "Nemanja Rakićević",
    role: "Staff Research Scientist · Google DeepMind",
    avatar: "./img/nemanja_profile.jpg",
    copyright: "© 2026 Nemanja Rakićević",
    location: "London, UK"
  },
  nav: [
    { id: "about", label: "About", href: "./index.html" },
    { id: "publications", label: "Publications", href: "./publications.html" },
    { id: "experience", label: "Experience", href: "./experience.html" },
    { id: "projects", label: "Projects", href: "./projects.html" },
    { id: "writing", label: "Writing", href: "./writing.html" }
  ],
  socials: [
    {
      id: "cv",
      label: "Curriculum Vitae",
      href: "./files/NemanjaRakicevic_CV.pdf",
      icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="8" y1="13" x2="16" y2="13"/><line x1="8" y1="17" x2="13" y2="17"/></svg>'
    },
    {
      id: "scholar",
      label: "Google Scholar",
      href: "https://scholar.google.com/citations?user=tzpWmRoAAAAJ",
      icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M22 10v6M2 10l10-5 10 5-10 5z"/><path d="M6 12v5c3 3 9 3 12 0v-5"/></svg>'
    },
    {
      id: "github",
      label: "GitHub",
      href: "https://github.com/nemanja-rakicevic",
      icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M15 22v-4a4.8 4.8 0 0 0-1-3.5c3 0 6-2 6-5.5.08-1.25-.27-2.48-1-3.5.28-1.15.28-2.35 0-3.5 0 0-1 0-3 1.5-2.64-.5-5.36-.5-8 0C6 2 5 2 5 2c-.3 1.15-.3 2.35 0 3.5A5.403 5.403 0 0 0 4 9c0 3.5 3 5.5 6 5.5-.39.49-.68 1.05-.85 1.65-.17.6-.22 1.23-.15 1.85v4"/><path d="M9 18c-4.51 2-5-2-7-2"/></svg>'
    },
    {
      id: "linkedin",
      label: "LinkedIn",
      href: "https://uk.linkedin.com/in/nemanja-rakicevic",
      icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M16 8a6 6 0 0 1 6 6v7h-4v-7a2 2 0 0 0-2-2 2 2 0 0 0-2 2v7h-4v-7a6 6 0 0 1 6-6z"/><rect x="2" y="9" width="4" height="12"/><circle cx="4" cy="4" r="2"/></svg>'
    },
    {
      id: "x",
      label: "X (Twitter)",
      href: "https://x.com/nrkcv",
      icon: '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M18.244 2.25h3.308l-7.227 8.26 8.502 11.24H16.17l-5.214-6.817L4.99 21.75H1.68l7.73-8.835L1.254 2.25H8.08l4.713 6.231zm-1.161 17.52h1.833L7.084 4.126H5.117z"/></svg>'
    }
  ],
  publications: [
    {
      year: 2023,
      tags: ["llm"],
      title: "Gemini: A family of highly capable multimodal models",
      authorsHtml: "Gemini Team",
      venue: "arXiv",
      note: "",
      links: [
        { label: "pdf", href: "https://arxiv.org/pdf/2312.11805.pdf" },
        { label: "blog", href: "https://blog.google/technology/ai/google-gemini-ai/" }
      ],
      bibtex: `@article{team2023gemini,
  title={Gemini: a family of highly capable multimodal models},
  author={Team, Gemini and Anil, Rohan and Borgeaud, Sebastian and Wu, Yonghui and Alayrac, Jean-Baptiste and Yu, Jiahui and Soricut, Radu and Schalkwyk, Johan and Dai, Andrew M and Hauth, Anja and others},
  journal={arXiv preprint arXiv:2312.11805},
  year={2023}
}`
    },
    {
      year: 2023,
      tags: ["llm", "rl"],
      title: "Human-timescale adaptation in an open-ended task space",
      authorsHtml: "AdA team: Jakob Bauer, Kate Baumli, Feryal Behbahani, Avishkar Bhoopchand, Nathalie Bradley-Schmieg, Michael Chang, Natalie Clay, Adrian Collister, Vibhavari Dasagi, Lucy Gonzalez, Karol Gregor, Edward Hughes, Sheleem Kashem, Maria Loks-Thompson, Hannah Openshaw, Jack Parker-Holder, Shreya Pathak, Nicolas Perez-Nieves, <strong>Nemanja Rakicevic</strong>, Tim Rocktäschel, Yannick Schroecker, Satinder Singh, Jakub Sygnowski, Karl Tuyls, Sarah York, Alexander Zacherl, Lei M Zhang",
      venue: "International Conference on Machine Learning (ICML), 2023",
      note: "Oral presentation",
      links: [
        { label: "pdf", href: "https://arxiv.org/abs/2301.07608" },
        { label: "website", href: "https://sites.google.com/view/adaptive-agent/" },
        { label: "New Scientist", href: "https://www.newscientist.com/article/2357017-deepmind-ai-is-as-fast-as-humans-at-solving-previously-unseen-tasks/" }
      ],
      bibtex: `@article{bauer2023human,
  title={Human-Timescale Adaptation in an Open-Ended Task Space},
  author={Bauer, Jakob and Baumli, Kate and Behbahani, Feryal and Bhoopchand, Avishkar and Bradley-Schmieg, Nathalie and Chang, Michael and Clay, Natalie and Collister, Adrian and Dasagi, Vibhavari and Gonzalez, Lucy and others},
  year={2023}
}`
    },
    {
      year: 2021,
      tags: ["rl"],
      title: "Policy Manifold Search: Exploring the Manifold Hypothesis for Diversity-based Neuroevolution",
      authorsHtml: "<strong>N. Rakicevic</strong>, A. Cully and P. Kormushev",
      venue: "Genetic and Evolutionary Computation Conference (GECCO), 2021",
      note: "",
      links: [
        { label: "pdf", href: "https://arxiv.org/pdf/2104.13424.pdf" },
        { label: "website", href: "https://sites.google.com/view/policy-manifold-search" },
        { label: "video", href: "https://youtu.be/zItwLMdwYCw" },
        { label: "code", href: "https://github.com/nemanja-rakicevic/policy_manifold_search" }
      ],
      bibtex: `@inproceedings{rakicevic2021policy,
  title={Policy manifold search: exploring the manifold hypothesis for diversity-based neuroevolution},
  author={Rakicevic, Nemanja and Cully, Antoine and Kormushev, Petar},
  booktitle={Proceedings of the Genetic and Evolutionary Computation Conference},
  pages={901--909},
  year={2021}
}`
    },
    {
      year: 2021,
      tags: ["robotics"],
      title: "ResQbot 2.0: An Improved Design of a Mobile Rescue Robot with an Inflatable Neck Securing Device for Safe Casualty Extraction",
      authorsHtml: "R.P. Saputra, <strong>N. Rakicevic</strong>, I. Kuder, J. Bilsdorfer, A. Gough, A. Dakin, E. de Cocker, S. Rock, R. Harpin and P. Kormushev",
      venue: "Applied Sciences · Multidisciplinary Digital Publishing Institute (MDPI), 2021",
      note: "",
      links: [
        { label: "pdf", href: "https://www.mdpi.com/2076-3417/11/12/5414" }
      ],
      bibtex: `@article{saputra2021resqbot,
  title={ResQbot 2.0: An Improved Design of a Mobile Rescue Robot with an Inflatable Neck Securing Device for Safe Casualty Extraction},
  author={Saputra, Roni Permana and Rakicevic, Nemanja and Kuder, Isabelle and Bilsdorfer, Joel and Gough, Alexander and Dakin, Alexandra and de Cocker, Emma and Rock, Shaun and Harpin, Richard and Kormushev, Petar},
  journal={Applied Sciences},
  volume={11},
  number={12},
  pages={5414},
  year={2021},
  publisher={Multidisciplinary Digital Publishing Institute}
}`
    },
    {
      year: 2021,
      tags: ["robotics"],
      title: "Hierarchical Decomposed-Objective Model Predictive Control for Autonomous Casualty Extraction",
      authorsHtml: "R.P. Saputra, <strong>N. Rakicevic</strong>, D. Chappell, K. Wang and P. Kormushev",
      venue: "IEEE Access, 2021",
      note: "",
      links: [
        { label: "pdf", href: "https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=9369351" },
        { label: "website", href: "https://sites.google.com/view/hido-mpc-resqbot" }
      ],
      bibtex: `@article{saputra2021hierarchical,
  title={Hierarchical Decomposed-Objective Model Predictive Control for Autonomous Casualty Extraction},
  author={Saputra, Roni Permana and Rakicevic, Nemanja and Chappell, Digby and Wang, Ke and Kormushev, Petar},
  journal={IEEE Access},
  volume={9},
  pages={39656--39679},
  year={2021},
  publisher={IEEE},
  doi={10.1109/ACCESS.2021.3063782}
}`
    },
    {
      year: 2020,
      tags: ["rl"],
      title: "Policy Manifold Search for Improving Diversity-based Neuroevolution",
      authorsHtml: "<strong>N. Rakicevic</strong>, A. Cully and P. Kormushev",
      venue: "Beyond Backpropagation: Novel Ideas for Training Neural Architectures Workshop (NeurIPS'20)",
      note: "Oral · 8% acceptance rate",
      links: [
        { label: "pdf", href: "https://arxiv.org/pdf/2012.08676.pdf" },
        { label: "video", href: "https://slideslive.com/38942369/policy-manifold-search-for-improving-diversitybased-neuroevolution?ref=account-folder-62078-folders" },
        { label: "poster", href: "./files/2020_BBWS_poster.pdf" }
      ],
      bibtex: `@inproceedings{rakicevic2020policy,
  title={Policy Manifold Search for Improving Diversity-based Neuroevolution},
  author={Rakicevic, Nemanja and Cully, Antoine and Kormushev, Petar},
  booktitle={NeurIPS 2020 Beyond Backpropagation: Novel Ideas for Training Neural Architectures, 34th Conference on Neural Information Processing Systems (NeurIPS), Vancouver, Canada},
  year={2020}
}`
    },
    {
      year: 2019,
      tags: ["robotics"],
      title: "Sim-to-Real Learning for Casualty Detection from Ground Projected Point Cloud Data",
      authorsHtml: "R.P. Saputra, <strong>N. Rakicevic</strong> and P. Kormushev",
      venue: "International Conference on Intelligent Robots and Systems (IROS), 2019",
      note: "",
      links: [
        { label: "pdf", href: "https://arxiv.org/pdf/1908.03057.pdf" },
        { label: "website", href: "https://sites.google.com/view/sim-to-real-resqnet/" }
      ],
      bibtex: `@inproceedings{saputra2019sim,
  title={Sim-to-Real Learning for Casualty Detection from Ground Projected Point Cloud Data},
  author={Saputra, Roni Permana and Rakicevic, Nemanja and Kormushev, Petar},
  booktitle={2019 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  pages={3918--3925},
  year={2019},
  organization={IEEE}
}`
    },
    {
      year: 2019,
      tags: ["rl", "robotics"],
      title: "Active Learning via Informed Search in Movement Parameter Space for Efficient Robot Task Learning and Transfer",
      authorsHtml: "<strong>N. Rakicevic</strong> and P. Kormushev",
      venue: "Autonomous Robots (AURO), 2019",
      note: "",
      links: [
        { label: "pdf", href: "https://link.springer.com/article/10.1007/s10514-019-09842-7" },
        { label: "website", href: "https://sites.google.com/view/informedsearch" },
        { label: "code", href: "https://github.com/nemanja-rakicevic/informed_search" }
      ],
      bibtex: `@article{rakicevic2019active,
  title={Active learning via informed search in movement parameter space for efficient robot task learning and transfer},
  author={Rakicevic, Nemanja and Kormushev, Petar},
  journal={Autonomous Robots},
  volume={43},
  number={8},
  pages={1917--1935},
  year={2019},
  publisher={Springer}
}`
    },
    {
      year: 2017,
      tags: ["rl", "robotics"],
      title: "Efficient Robot Task Learning and Transfer via Informed Search in Movement Parameter Space",
      authorsHtml: "<strong>N. Rakicevic</strong> and P. Kormushev",
      venue: "Workshop on Acting and Interacting in the Real World: Challenges in Robot Learning (AIRW, NIPS'17)",
      note: "",
      links: [
        { label: "pdf", href: "./files/2017_AIRW.pdf" }
      ],
      bibtex: `@inproceedings{rakicevic2017efficient,
  title={Efficient robot task learning and transfer via informed search in movement parameter space},
  author={Rakicevic, Nemanja and Kormushev, Petar},
  booktitle={NIPS 2017 Workshop on Acting and Interacting in the Real World: Challenges in Robot Learning, 31st Conference on Neural Information Processing Systems (NIPS), California, USA},
  year={2017}
}`
    },
    {
      year: 2016,
      tags: ["affect"],
      title: "Multi-modal Neural Conditional Ordinal Random Fields for Agreement Level Estimation",
      authorsHtml: "<strong>N. Rakicevic</strong>, O. Rudovic, S. Petridis and M. Pantic",
      venue: "International Conference on Pattern Recognition (ICPR'16)",
      note: "",
      links: [
        { label: "pdf", href: "./files/2016_ICPR.pdf" }
      ],
      bibtex: `@inproceedings{rakicevic2016multi,
  title={Multi-modal neural conditional ordinal random fields for agreement level estimation},
  author={Rakicevic, Nemanja and Rudovic, Ognjen and Petridis, Stavros and Pantic, Maja},
  booktitle={2016 23rd International Conference on Pattern Recognition (ICPR)},
  pages={2228--2233},
  year={2016},
  organization={IEEE}
}`
    },
    {
      year: 2015,
      tags: ["affect"],
      title: "Neural Conditional Ordinal Random Fields for Agreement Level Estimation",
      authorsHtml: "<strong>N. Rakicevic</strong>, O. Rudovic, S. Petridis and M. Pantic",
      venue: "1st International Workshop on Automatic Sentiment Analysis in the Wild (WASA'15, ACII'15)",
      note: "",
      links: [
        { label: "pdf", href: "./files/2015_WASA.pdf" }
      ],
      bibtex: `@inproceedings{rakicevic2015neural,
  title={Neural conditional ordinal random fields for agreement level estimation},
  author={Rakicevic, Nemanja and Rudovic, Ognjen and Petridis, Stavros and Pantic, Maja},
  booktitle={2015 International Conference on Affective Computing and Intelligent Interaction (ACII)},
  pages={885--890},
  year={2015},
  organization={IEEE}
}`
    }
  ],
  experience: [
    {
      period: "2021 — Present",
      current: true,
      title: "Staff Research Scientist · Google DeepMind",
      sub: "London, UK",
      descHtml: 'Working on <a href="https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/" target="_blank" rel="noopener noreferrer">Nano Banana</a> image generation models at <a href="https://deepmind.google/" target="_blank" rel="noopener noreferrer">Google DeepMind</a>. Previously worked on function calling for LLMs, exploration in Reinforcement Learning, and agent–task co-evolution.'
    },
    {
      period: "2016 — 2021",
      current: false,
      title: "PhD · Robot Intelligence Lab, Imperial College London",
      sub: "Supervised by Dr. Petar Kormushev · DeepMind Robotics Lab Internship",
      descHtml: 'Completed my PhD in the <a href="https://www.imperial.ac.uk/robot-intelligence/" target="_blank" rel="noopener noreferrer">Robot Intelligence Lab</a> under <a href="http://kormushev.com/" target="_blank" rel="noopener noreferrer">Dr Petar Kormushev</a>, with the thesis <em>"Parameter space abstractions for diversity-based policy search"</em>. During my PhD I interned at <a href="https://deepmind.google/" target="_blank" rel="noopener noreferrer">DeepMind</a> at the Robotics Lab, hosted by <a href="https://iron76.github.io/" target="_blank" rel="noopener noreferrer">Francesco Nori</a>.'
    },
    {
      period: "2015 — 2016",
      current: false,
      title: "Research Assistant · iBug Group, Imperial College London",
      sub: "Department of Computing",
      descHtml: 'Worked in the <a href="http://ibug.doc.ic.ac.uk/" target="_blank" rel="noopener noreferrer">iBug group</a> applying deep learning methods for human emotion recognition based on multimodal data (facial expressions and speech).'
    },
    {
      period: "2013 — 2014",
      current: false,
      title: "Research Engineer · LAAS-CNRS, Toulouse",
      sub: "RIS Group (Robotics and Interactions)",
      descHtml: 'Worked as a research engineer in the <a href="https://www.laas.fr/public/en/ris" target="_blank" rel="noopener noreferrer">RIS group</a> on rover locomotion diagnostics using sequential machine learning models.'
    },
    {
      period: "2011 — 2013",
      current: false,
      title: "MSc · EMARO (European Masters on Advanced Robotics)",
      sub: "Double-degree Master's program",
      descHtml: 'Completed the double-degree <a href="http://emaro.irccyn.ec-nantes.fr/" target="_blank" rel="noopener noreferrer">EMARO</a> program in advanced robotics and was awarded the MSc degree in 2013.'
    },
    {
      period: "2007 — 2011",
      current: false,
      title: "BSc in Mechatronics, Robotics & Automation · University of Novi Sad",
      sub: "Faculty of Technical Sciences",
      descHtml: "Obtained my BSc degree in Mechatronics, Robotics and Automation at the Faculty of Technical Sciences, University of Novi Sad in 2011."
    }
  ],
  projects: [
    {
      title: "(Dis)Agreement Analysis",
      tag: "Multimodal ML · iBug",
      desc: "Using multi-modal data to estimate inter-personal (dis)agreement.",
      img: "./img/portfolio/p7_ibug.png",
      href: "./projects/disagreement-analysis.html"
    },
    {
      title: "“Mana” Rover",
      tag: "Robotics · LAAS-CNRS",
      desc: "Sequential ML methods to understand the terrain for rover control.",
      img: "./img/portfolio/p6_laas.png",
      href: "./projects/mana-rover.html"
    },
    {
      title: "“Cuatro” Rover",
      tag: "MSc Thesis · Keio",
      desc: "Fuzzy-based rover control for mapping and obstacle avoidance.",
      img: "./img/portfolio/p5_keio_2.png",
      href: "./projects/cuatro-rover.html"
    },
    {
      title: "“Cristoforo” Robosub",
      tag: "MSc Project · AUV",
      desc: "Electronics for an autonomous underwater vehicle to compete at NURC SAUC-E.",
      img: "./img/portfolio/p4_nurc.png",
      href: "./projects/robosub.html"
    },
    {
      title: "AI Chasing Game",
      tag: "Game AI",
      desc: "Potential-field based game agent development for a PacMan-like game.",
      img: "./img/portfolio/p3_game.png",
      href: "./projects/ai-game.html"
    },
    {
      title: "“Maximilian” (EUROBOT 2011)",
      tag: "BSc Thesis · Competition",
      desc: "Mobile robot built to compete at the EUROBOT 2011 competition.",
      img: "./img/portfolio/p2_eurobot.png",
      href: "./projects/eurobot-2011.html"
    },
    {
      title: "IMP Rover",
      tag: "Undergrad Internship",
      desc: "Developing a controller for gripper and wheel movement.",
      img: "./img/portfolio/p1_imp.png",
      href: "./projects/imp-rover.html"
    }
  ],
  writing: {
    posts: [
      {
        title: "NeurIPS Conference: Historical Data Analysis",
        meta: "Medium",
        href: "https://medium.com/p/e45f7641d232",
        external: true
      },
      {
        title: "Policy Gradient: A Step-by-Step Explanation",
        meta: "Tutorial & Notebook",
        href: "./html_files/blog_policy_gradient.html",
        external: false
      }
    ],
    guides: [
      {
        title: "Reinforcement Learning Algorithms — Visual & Code Mastery Guide",
        meta: "Interactive Guide",
        href: "./guides/rl_algorithms/index.html"
      },
      {
        title: "Diffusion Models, SOTA Architectures, Transfusion & RL",
        meta: "Interactive Guide",
        href: "./guides/diffusion_models/index.html"
      }
    ],
    links: [
      {
        title: "GitHub branching workflow",
        meta: "blog.scottlowe.org",
        href: "https://blog.scottlowe.org/2015/01/27/using-fork-branch-git-workflow/"
      },
      {
        title: "Writing a good paper",
        meta: "NeurIPS Criteria",
        href: "https://nips.cc/Conferences/2015/PaperInformation/EvaluationCriteria"
      },
      {
        title: "Writing a good peer review",
        meta: "Springer Guide",
        href: "https://www.springer.com/gb/authors-editors/authorandreviewertutorials/howtopeerreview"
      },
      {
        title: "How to write proofs: a quick guide",
        meta: "PDF",
        href: "https://deopurkar.github.io/teaching/algebra1/cheng.pdf"
      }
    ]
  }
};
