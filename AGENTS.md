## Development

When starting the dev server, use background mode:

```
astro dev --background
```

Manage the background server with `astro dev stop`, `astro dev status`, and `astro dev logs`.

## Documentation

Full documentation: https://docs.astro.build

Consult these guides before working on related tasks:

- [Adding pages, dynamic routes, or middleware](https://docs.astro.build/en/guides/routing/)
- [Working with Astro components](https://docs.astro.build/en/basics/astro-components/)
- [Using React, Vue, Svelte, or other framework components](https://docs.astro.build/en/guides/framework-components/)
- [Adding or managing content](https://docs.astro.build/en/guides/content-collections/)
- [Adding styles or using Tailwind](https://docs.astro.build/en/guides/styling/)
- [Supporting multiple languages](https://docs.astro.build/en/guides/internationalization/)

## Content

Chapter markdown lives in `src/content/docs/`. Every page needs Starlight frontmatter
with a `title` and a `description`.

## Writing style

All chapter prose uses the simple-english skill in `.agents/skills/simple-english/`.
Apply its rules when you write or edit prose: short sentences, active voice, simple
tenses, one word one meaning, no em-dashes, no semicolons, no contractions, no
`should`/`may`/`might`/`could`. Never change code, commands, paths, or quoted errors.

Run `npm run lint:ste` to check the chapters after an edit.
