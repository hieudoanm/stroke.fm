import type { MetadataRoute } from 'next';
import { SITE_URL } from '@/lib/seo';
export const dynamic = 'force-static';

const AI_CRAWLERS = [
  'GPTBot',
  'OAI-SearchBot',
  'ChatGPT-User',
  'ClaudeBot',
  'Claude-User',
  'PerplexityBot',
  'Google-Extended',
  'Applebot-Extended',
  'CCBot',
];

const robots = (): MetadataRoute.Robots => ({
  rules: [
    { userAgent: '*', allow: '/' },
    { userAgent: AI_CRAWLERS, allow: '/' },
  ],
  sitemap: `${SITE_URL}sitemap.xml`,
});

export default robots;
