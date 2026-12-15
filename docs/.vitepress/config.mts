import { defineConfig } from 'vitepress';

export default defineConfig({
  lang: 'en-US',
  title: 'quartz',
  description:
    'Subquadratic, looped-depth, dual-head multimodal inference engine and static Rust CLI on Gemma 4',
  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: '/quartz.svg' }],
    ['link', { rel: 'apple-touch-icon', href: '/quartz.png' }],
    ['meta', { property: 'og:image', content: 'https://quartz.gemologic.dev/quartz.png' }],
  ],
  themeConfig: {
    logo: '/quartz.svg',
    nav: [
      { text: 'Home', link: '/' },
      { text: 'Getting Started', link: '/getting-started' },
      { text: 'Examples', link: '/examples' },
      { text: 'qz CLI', link: '/qz-cli' },
      { text: 'Benchmarks', link: '/benchmarks' },
      { text: 'Architecture', link: '/architecture' },
    ],
    sidebar: [
      {
        text: 'Introduction',
        items: [
          { text: 'Getting Started', link: '/getting-started' },
          { text: 'Architecture & What We Built', link: '/architecture' },
        ],
      },
      {
        text: 'Using qz',
        items: [
          { text: 'Examples & Cookbook', link: '/examples' },
          { text: 'qz CLI Reference', link: '/qz-cli' },
        ],
      },
      {
        text: 'Operations & Performance',
        items: [
          { text: 'Server, Security & API', link: '/server-and-api' },
          { text: 'Benchmarks (3090, 5090 & CPU)', link: '/benchmarks' },
        ],
      },
    ],
    socialLinks: [
      { icon: 'github', link: 'https://github.com/jpetrucciani/quartz' },
    ],
    search: {
      provider: 'local',
    },
    editLink: {
      pattern: 'https://github.com/jpetrucciani/quartz/edit/main/docs/:path',
      text: 'Edit this page on GitHub',
    },
  },
  markdown: {
    config: (md) => {
      // Rewrite relative `../<repo-file>` links (used in docs/*.md on GitHub) to GitHub blob URLs
      const defaultRender =
        md.renderer.rules.link_open ||
        ((tokens, idx, options, _env, self) => self.renderToken(tokens, idx, options));
      md.renderer.rules.link_open = (tokens, idx, options, env, self) => {
        const hrefIdx = tokens[idx].attrIndex('href');
        if (hrefIdx >= 0) {
          const href = tokens[idx].attrs?.[hrefIdx]?.[1];
          if (href && href.startsWith('../')) {
            const rel = href.replace(/^\.\.\//, '');
            tokens[idx].attrs![hrefIdx][1] =
              `https://github.com/jpetrucciani/quartz/blob/main/${rel}`;
          }
        }
        return defaultRender(tokens, idx, options, env, self);
      };
    },
  },
  cleanUrls: true,
  sitemap: {
    hostname: 'https://quartz.gemologic.dev',
    lastmodDateOnly: false,
  },
});
