# Agents & RAG Lab

A hands-on lab for building an agent and then adding retrieval-augmented generation (RAG). Everything runs locally with [LangGraph](https://langchain-ai.github.io/langgraph/) and [Ollama](https://ollama.com).

## Setup

```bash
brew install ollama && ollama serve       # or install from ollama.com
ollama pull qwen3:4b-instruct             # chat model (or qwen3:14b)
ollama pull qwen3:4b                      # thinking model, used in section 2
ollama pull nomic-embed-text              # embedding model

python3 -m venv .venv && source .venv/bin/activate
pip install langgraph langchain-ollama numpy jupyter
jupyter notebook agents_rag_lab.ipynb
```

## Contents

- `agents_rag_lab.ipynb`: the lab, in two parts
  - **Agents:** the LLM on its own, reasoning vs. no reasoning, state, short- and long-term memory, context management, a summarization node, tools, and the agent harness
  - **RAG:** why RAG is needed, embeddings and distance metrics, RAG over a docs site, and RAG as an agent tool
  - **Practice:** build an MkDocs guide agent with a RAG tool and a `get_time` tool (last section)
- `handbook/`: a small MkDocs site for a fictional company. It's the knowledge base the RAG part searches.

<!-- practice:start -->
## Practice: MkDocs guide agent

A LangGraph agent that helps people use MkDocs. It has two tools: `search_mkdocs_docs(query)` (RAG over the MkDocs user guides) and `get_time(timezone)`. Agent model: `qwen3:4b` with reasoning (Ollama), chosen because `qwen3:4b-instruct` often skipped tools. The code is in the last section of `agents_rag_lab.ipynb`.

### Run it (Windows PowerShell)

~~~~powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull qwen3:4b-instruct
ollama pull qwen3:4b
ollama pull nomic-embed-text
git clone --depth 1 https://github.com/mkdocs/mkdocs.git
jupyter notebook agents_rag_lab.ipynb
~~~~

### 1. Chunking method

Split by `#`, `##` and `###` headings (lines inside code fences are not treated as headings). Sections that are too long are split again with `RecursiveCharacterTextSplitter` (chunk_size=1200, chunk_overlap=150). Each chunk starts with its heading path.

Why: a documentation section usually covers one topic, so it makes a focused search result. The size limit stops long sections from mixing many ideas, the overlap keeps context across a cut, and the heading path tells us what a piece is about.

Result: 123 chunks from 9 files (min 44, average 770, max 1273 characters).

### 2. Chunk cleaning

- Remove HTML comments and known HTML tags only, so placeholders such as `<name>` survive.
- Turn admonitions (`!!! note "Title"`) into `Note: Title`.
- Keep the text of links and images, drop the URLs and link definitions.
- Remove `{#id}` anchors from headings and `:::` directives.
- Collapse extra blank lines.
- Keep code blocks and inline code unchanged.

Why: markup and URLs add noise to the embedding without adding meaning, while code and YAML examples are what users often need.

### 3. Embedding model

`nomic-embed-text` through Ollama (768 dimensions). It is small, runs locally and is made for text retrieval.

### 4. Vector DB and distance metric

Chroma, saved on disk in `chroma_db/`, with **cosine** distance (`hnsw:space = cosine`, lower is closer). Cosine compares the direction of two vectors, which is what carries the meaning of a text.

### 5. Sample questions and retrieved context

Top 3 chunks returned by the vector DB for each question (the agent's search tool returns the top 6). For the time-only and no-tool questions the results are not useful, which is why the agent should not search for them.

#### Docs only: How do I add a page to the navigation?

<details><summary>Retrieved context</summary>

**writing-your-docs.md** (cosine distance 0.312)

~~~~text
[Writing your docs > File layout > Configure Pages and Navigation]
The above example will result in two navigation items being created at the top
level and with their titles inferred from the contents of the Markdown file or,
if no title is defined within the file, of the file name. To override the title
in the `nav` setting add a title right before the filename.

```yaml
nav:
  - Home: index.md
  - About: about.md
```

Note that if a title is defined for a page in the navigation, that title will be
used throughout the site for that page and will override any title defined
within the page itself.

Navigation sub-sections can be created by listing related pages together under a
section title. For example:

```yaml
nav:
  - Home: index.md
  - User Guide:
    - Writing your docs: writing-your-docs.md
    - Styling your docs: styling-your-docs.md
  - About:
    - License: license.md
    - Release Notes: release-notes.md
```

With the above configuration we have three top level items: "Home", "User Guide"
and "About." "Home" is a link to the homepage for the site. Under the "User
Guide" section two pages are listed: "Writing your docs" and "Styling your
docs." Under the "About" section two more pages are listed: "License" and
"Release Notes."
~~~~

**writing-your-docs.md** (cosine distance 0.319)

~~~~text
[Writing your docs > File layout > Configure Pages and Navigation]
Note that a section cannot have a page assigned to it. Sections are only
containers for child pages and sub-sections. You may nest sections as deeply as
you like. However, be careful that you don't make it too difficult for your
users to navigate through the site navigation by over-complicating the nesting.
While sections may mirror your directory structure, they do not have to.

Any pages not listed in your navigation configuration will still be rendered and
included with the built site, however, they will not be linked from the global
navigation and will not be included in the `previous` and `next` links. Such
pages will be "hidden" unless linked to directly.
~~~~

**configuration.md** (cosine distance 0.330)

~~~~text
[Configuration > Documentation layout > nav]
This setting is used to determine the format and layout of the global navigation
for the site. A minimal navigation configuration could look like this:

```yaml
nav:
  - 'index.md'
  - 'about.md'
```

All paths in the navigation configuration must be relative to the
`docs_dir` configuration option. See the section on configuring pages and navigation for a more detailed breakdown, including how to create
sub-sections.

Navigation items may also include links to external sites. While titles are
optional for internal links, they are required for external links. An external
link may be a full URL or a relative URL. Any path which is not found in the
files is assumed to be an external link. See the section about Meta-Data on
how MkDocs determines the page title of a document.

```yaml
nav:
  - Introduction: 'index.md'
  - 'about.md'
  - 'Issue Tracker': 'https://example.com/'
```

In the above example, the first two items point to local files while the third
points to an external site.
~~~~

</details>

#### Docs only: How do I deploy my docs to GitHub Pages?

<details><summary>Retrieved context</summary>

**deploying-your-docs.md** (cosine distance 0.162)

~~~~text
[Deploying your docs > GitHub Pages]
If you host the source code for a project on GitHub, you can easily use
GitHub Pages to host the documentation for your project. There are two basic
Pages sites. They are nearly identical but have some important differences,
which require a different work flow when deploying.
~~~~

**deploying-your-docs.md** (cosine distance 0.214)

~~~~text
[Deploying your docs > GitHub Pages > Organization and User Pages]
User and Organization Pages sites are not tied to a specific project, and the
site files are deployed to the `master` branch in a dedicated repository named
with the GitHub account name. Therefore, you need working copies of two
repositories on our local system. For example, consider the following file
structure:

```text
my-project/
    mkdocs.yml
    docs/
orgname.github.io/
```

After making and verifying updates to your project you need to change
directories to the `orgname.github.io` repository and call the
`mkdocs gh-deploy` command from there:

```sh
cd ../orgname.github.io/
mkdocs gh-deploy --config-file ../my-project/mkdocs.yml --remote-branch master
```

Note that you need to explicitly point to the `mkdocs.yml` configuration file as
it is no longer in the current working directory. You also need to inform the
deploy script to commit to the `master` branch. You may override the default
with the remote_branch configuration setting, but if you forget to change
directories before running the deploy script, it will commit to the `master`
branch of your project, which you probably don't want.
~~~~

**deploying-your-docs.md** (cosine distance 0.215)

~~~~text
[Deploying your docs > GitHub Pages > Project Pages]
Project Pages sites are simpler as the site files get deployed to a branch
within the project repository (`gh-pages` by default). After you `checkout` the
primary working branch (usually `master`) of the git repository where you
maintain the source documentation for your project, run the following command:

```sh
mkdocs gh-deploy
```

That's it! Behind the scenes, MkDocs will build your docs and use the
ghp-import tool to commit them to the `gh-pages` branch and push the
`gh-pages` branch to GitHub.

Use `mkdocs gh-deploy --help` to get a full list of options available for the
`gh-deploy` command.

Be aware that you will not be able to review the built site before it is pushed
to GitHub. Therefore, you may want to verify any changes you make to the docs
beforehand by using the `build` or `serve` commands and reviewing the built
files locally.

WARNING:
You should never edit files in your pages repository by hand if you're using
the `gh-deploy` command because you will lose your work the next time you
run the command.
~~~~

</details>

#### Time only: What's today's date?

<details><summary>Retrieved context</summary>

**configuration.md** (cosine distance 0.535)

~~~~text
[Configuration]
Guide to all available configuration settings.

---
~~~~

**choosing-your-theme.md** (cosine distance 0.541)

~~~~text
[Choosing your Theme > mkdocs]
*   **`navigation_depth`**: The maximum depth of the navigation tree in the
    sidebar. Default: `2`.

*   **`locale`**{ #mkdocs-locale }: The locale (language/location) used to
    build the theme. If your locale is not yet supported, it will fall back
    to the default.

    The following locales are supported by this theme:

    * `en`: English (default)
    * (see the list of existing directories `mkdocs/themes/mkdocs/locales/*/`)

    See the guide on localizing your theme for more information.
~~~~

**configuration.md** (cosine distance 0.545)

~~~~text
[Configuration > Live Reloading > dev_addr]
Determines the address used when running `mkdocs serve`. Must be of the format
`IP:PORT`.

Allows a custom default to be set without the need to pass it through the
`--dev-addr` option every time the `mkdocs serve` command is called.

**default**: `'127.0.0.1:8000'`

See also: site_url.
~~~~

</details>

#### Both tools: Give me the copyright line for my mkdocs.yml with the current year.

<details><summary>Retrieved context</summary>

**configuration.md** (cosine distance 0.365)

~~~~text
[Configuration > Project information > copyright]
Set the copyright information to be included in the documentation by the theme.

**default**: `null`
~~~~

**choosing-your-theme.md** (cosine distance 0.366)

~~~~text
[Choosing your Theme > mkdocs]
```yaml
        theme:
          name: mkdocs
          analytics:
            gtag: G-ABC123
        ```

        When set to the default (`null`) Google Analytics is disabled for the
        site.

*   **`shortcuts`**: Defines keyboard shortcut keys.

    ```yaml
    theme:
      name: mkdocs
      shortcuts:
        help: 191    # ?
        next: 78     # n
        previous: 80 # p
        search: 83   # s
    ```

    All values must be numeric key codes. It is best to use keys that are
    available on all keyboards. You may use <https://keycode.info/> to determine
    the key code for a given key.

    *   **`help`**: Display a help modal that lists the keyboard shortcuts.
        Default: `191` (&quest;)

    *   **`next`**: Navigate to the "next" page. Default: `78` (n)

    *   **`previous`**: Navigate to the "previous" page. Default: `80` (p)

    *   **`search`**: Display the search modal. Default: `83` (s)

*   **`navigation_depth`**: The maximum depth of the navigation tree in the
    sidebar. Default: `2`.
~~~~

**localizing-your-theme.md** (cosine distance 0.369)

~~~~text
[Localizing Your Theme > Usage]
To specify the locale that MkDocs should use, set the locale
parameter of the theme configuration option to the appropriate code.

For example, to build the `mkdocs` theme in French you would use the following
in your `mkdocs.yml` configuration file:

```yaml
theme:
  name: mkdocs
  locale: fr
```
~~~~

</details>

#### No tool: Hi, what can you help me with?

<details><summary>Retrieved context</summary>

**localizing-your-theme.md** (cosine distance 0.440)

~~~~text
[Localizing Your Theme > Contributing theme translations]
If a theme has not yet been translated into your language, feel free to
contribute a translation using the Translation Guide.
~~~~

**README.md** (cosine distance 0.446)

~~~~text
[User Guide]
Building Documentation with MkDocs

---

The MkDocs User Guide provides documentation for users of MkDocs. See
Getting Started for an introductory tutorial. You can jump directly to a
page listed below, or use the *next* and *previous* buttons in the navigation
bar at the top of the page to move through the documentation in order.

- Installation
- Writing Your Docs
- Choosing Your Theme
- Customizing Your Theme
- Localizing Your Theme
- Configuration
- Command Line Interface
- Deploying Your Docs
~~~~

**configuration.md** (cosine distance 0.449)

~~~~text
[Configuration]
Guide to all available configuration settings.

---
~~~~

</details>

### 6. The agent

`remember` saves lasting facts about the user, `agent` is the LLM that decides what to do, `tools` runs the two tools and loops back, and `summarize` shortens long conversations.

![Agent graph](graph.png)

### 7. Agent traces

#### Docs only: How do I add a page to the navigation?

**Tool calls**

- `search_mkdocs_docs` with arguments `{'query': 'add page to navigation'}`

**Final answer**

~~~~text
To add a page to the navigation, include its file path (relative to `docs_dir`) in the `nav` list of your `mkdocs.yml` file. Example:

```yaml
nav:
  - index.md
```
~~~~

#### Docs only: How do I deploy my docs to GitHub Pages?

**Tool calls**

- `search_mkdocs_docs` with arguments `{'query': 'deploy to GitHub Pages'}`

**Final answer**

~~~~text
To deploy MkDocs to GitHub Pages:

1. **Project Pages (simplest)**: Run `mkdocs gh-deploy` from your project's `master` branch. This automatically pushes built docs to the `gh-pages` branch.

2. **User/Organization Pages**: 
   - Create a separate repo (e.g., `orgname.github.io`)
   - Run `mkdocs gh-deploy --config-file ../your-project/mkdocs.yml --remote-branch master` from the repo directory

⚠️ **Important**: 
- Ensure no uncommitted changes exist before deploying
- For custom domains, add a `CNAME` file to your `docs_dir` root

Note: The `gh-deploy` command builds your site and pushes to GitHub automatically. Always verify changes locally before deploying.
~~~~

#### Time only: What's today's date?

**Tool calls**

- `get_time` with arguments `{'timezone': 'local'}`

**Final answer**

~~~~text
Today's date is Sunday, December 13, 2026.
~~~~

#### Both tools: Give me the copyright line for my mkdocs.yml with the current year.

**Tool calls**

- `search_mkdocs_docs` with arguments `{'query': 'copyright setting'}`
- `get_time` with arguments `{'timezone': 'local'}`

**Final answer**

~~~~text
copyright: "Copyright © 2026 Your Name"
~~~~

#### No tool: Hi, what can you help me with?

**Tool calls**

- no tool called

**Final answer**

~~~~text
I can help with MkDocs questions, configuration, and documentation. Just ask!
~~~~

<!-- practice:end -->
