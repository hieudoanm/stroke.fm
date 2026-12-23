import { describe, expect, it } from 'vitest';
import { metadata } from '../layout';
import manifest from '../manifest';
import robots from '../robots';
import sitemap from '../sitemap';
import { JSON_LD, OG_IMAGE, SITE_URL } from '@/lib/seo';

describe('SEO metadata', () => {
  it('uses the canonical project-site URL', () => {
    expect(SITE_URL).toBe('https://hieudoanm.github.io/stroke.fm/');
    expect(metadata.metadataBase?.toString()).toBe(SITE_URL);
    expect(metadata.alternates?.canonical).toBe(SITE_URL);
    expect(metadata.openGraph).toMatchObject({
      url: SITE_URL,
      locale: 'en_US',
      images: [OG_IMAGE],
    });
    expect(metadata.twitter).toMatchObject({
      card: 'summary_large_image',
      images: [OG_IMAGE.url],
    });
  });

  it('emits valid website and software structured data', () => {
    expect(JSON_LD['@context']).toBe('https://schema.org');
    expect(JSON_LD['@graph']).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ '@type': 'WebSite', url: SITE_URL }),
        expect.objectContaining({
          '@type': 'SoftwareApplication',
          applicationCategory: 'ScientificApplication',
        }),
      ])
    );
  });
});

describe('SEO metadata routes', () => {
  it('allows crawlers and points to the sitemap', () => {
    expect(robots()).toEqual({
      rules: [
        { userAgent: '*', allow: '/' },
        {
          userAgent: [
            'GPTBot',
            'OAI-SearchBot',
            'ChatGPT-User',
            'ClaudeBot',
            'Claude-User',
            'PerplexityBot',
            'Google-Extended',
            'Applebot-Extended',
            'CCBot',
          ],
          allow: '/',
        },
      ],
      sitemap: `${SITE_URL}sitemap.xml`,
    });
  });

  it('lists the home page in the sitemap', () => {
    const [entry] = sitemap();
    expect(entry).toMatchObject({
      url: SITE_URL,
      changeFrequency: 'weekly',
      priority: 1,
    });
    expect(entry.lastModified).toBeInstanceOf(Date);
  });

  it('defines an installable monochrome web manifest', () => {
    const result = manifest();
    expect(result).toMatchObject({
      short_name: 'stroke.fm',
      start_url: '/',
      scope: '/',
      display: 'standalone',
      background_color: '#FAFAFA',
      theme_color: '#181818',
    });
    expect(result.icons).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ src: '/logo.svg', type: 'image/svg+xml' }),
        expect.objectContaining({ src: '/logo.png', type: 'image/png' }),
      ])
    );
  });
});
