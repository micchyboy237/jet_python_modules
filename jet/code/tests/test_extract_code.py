import os
import shutil
import tempfile
import unittest

from jet.code.extract_code import (
    CommentPathParser,
    ExtractorEngine,
    FlexibleHeadingPathParser,
)


class TestFlexibleHeadingPathParser(unittest.TestCase):
    def setUp(self):
        self.parser = FlexibleHeadingPathParser()

    def test_basic_heading_bold(self):
        text = "### **app.js**\n\n```javascript\nconsole.log('hi');\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].file_path, "app.js")
        self.assertEqual(blocks[0].language, "javascript")

    def test_heading_backticks(self):
        text = "#### `js/api.js`\nDescription here.\n\n```javascript\nconst x = 1;\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].file_path, "js/api.js")
        self.assertIn("const x = 1;", blocks[0].code_content)

    def test_heading_plain_text(self):
        text = "## styles/main.css\nSome context.\n\n```css\nbody { color: red; }\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].file_path, "styles/main.css")
        self.assertEqual(blocks[0].language, "css")

    def test_multiple_headings(self):
        text = """
        ### **file1.py**
        ```python
        print(1)
        ```
        #### `file2.ts`
        ```typescript
        const x = 1;
        ```
        """
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 2)
        paths = [b.file_path for b in blocks]
        self.assertIn("file1.py", paths)
        self.assertIn("file2.ts", paths)

    def test_invalid_filename(self):
        text = "### **Just a Title**\n\n```python\nprint(1)\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 0)

    def test_heading_with_numbered_prose(self):
        text = "### 3. Entry Point: `app.js`\n\n```javascript\nconsole.log('hi');\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].file_path, "app.js")

    def test_heading_with_action_prose(self):
        text = "### 4. Updated `index.html`\n\n```html\n<html></html>\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].file_path, "index.html")

    def test_heading_with_bold_prose(self):
        text = (
            "### Step 2: **src/config.ts**\n\n```typescript\nexport const x = 1;\n```"
        )
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].file_path, "src/config.ts")

    def test_heading_prose_only_filename_in_backticks(self):
        text = "### Create the file `packages/api/routes.py`\n\n```python\napp = 1\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].file_path, "packages/api/routes.py")

    def test_heading_filename_no_emphasis_with_prose(self):
        text = "### Update styles/main.css for layout\n\n```css\nbody {}\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].file_path, "styles/main.css")

    def test_heading_url_not_treated_as_filename(self):
        """'challenges.cloudflare.com' must not yield a 'challenges.c' path."""
        text = "### Cloudflare domains\n\n```python\nprint('cf')\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 0)

    def test_prose_filename_in_body_not_extracted(self):
        """A filename mentioned in body prose must not become a target file."""
        text = (
            "### `pkg/mod.py`\n"
            "```python\n"
            "print(1)\n"
            "```\n\n"
            "Delete the old file: remove playwright_helpers.py when done.\n"
        )
        blocks = self.parser.parse(text)
        paths = [b.file_path for b in blocks]
        self.assertIn("pkg/mod.py", paths)
        self.assertNotIn("playwright_helpers.py", paths)

    def test_prose_filename_between_blocks_breaks_ownership(self):
        """A filename-bearing prose line between a heading and the next
        fence detaches the heading from that fence (and does not promote
        the prose filename to a target either)."""
        text = (
            "### `first.py`\n"
            "```python\n"
            "print(1)\n"
            "```\n\n"
            "Unrelated prose mentioning second.py as an example.\n\n"
            "```python\n"
            "print(2)\n"
            "```\n"
        )
        blocks = self.parser.parse(text)
        paths = [b.file_path for b in blocks]
        self.assertIn("first.py", paths)
        self.assertNotIn("second.py", paths)
        self.assertEqual(paths.count("first.py"), 1)

    def test_heading_prose_gap_breaks_ownership(self):
        """A heading with a filename must own its fence directly; a
        paragraph in between detaches it from the next fence."""
        text = (
            "### `first.py`\n"
            "```python\n"
            "print(1)\n"
            "```\n\n"
            "Some unrelated prose paragraph with no filename.\n\n"
            "```python\n"
            "print(2)\n"
            "```\n"
        )
        blocks = self.parser.parse(text)
        paths = [b.file_path for b in blocks]
        self.assertIn("first.py", paths)
        # The second fence has no owning heading and must not inherit first.py
        self.assertEqual(paths.count("first.py"), 1)


class TestCommentPathParser(unittest.TestCase):
    def setUp(self):
        self.parser = CommentPathParser()

    def test_python_comment(self):
        text = "```python\n# /src/main.py\nprint('hello')\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].file_path, "src/main.py")

    def test_python_comment_with_file_prefix(self):
        text = "```python\n# file: src/main.py\nprint('hello')\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].file_path, "src/main.py")

    def test_js_comment_single_line(self):
        text = "```javascript\n// /lib/utils.js\nexport const a = 1;\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].file_path, "lib/utils.js")

    def test_js_comment_block(self):
        text = "```javascript\n/* /lib/utils.js */\nexport const a = 1;\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].file_path, "lib/utils.js")

    def test_html_comment(self):
        text = "```html\n<!-- /index.html -->\n<html></html>\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].file_path, "index.html")

    def test_css_comment(self):
        text = "```css\n/* styles/main.css */\nbody { color: red; }\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].file_path, "styles/main.css")

    def test_no_comment_path(self):
        text = "```python\nprint('no path')\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 0)

    def test_path_in_middle_of_code(self):
        text = "```python\nimport os\n# app.py\nprint('hello')\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].file_path, "app.py")

    def test_relative_path_without_leading_slash(self):
        text = "```python\n# src/main.py\nprint('hello')\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].file_path, "src/main.py")

    def test_typescript_comment(self):
        text = "```typescript\n// components/Button.tsx\nexport const Button = () => {};\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].file_path, "components/Button.tsx")

    def test_rust_comment(self):
        text = "```rust\n// src/main.rs\nfn main() {}\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].file_path, "src/main.rs")

    def test_sql_comment(self):
        text = "```sql\n-- queries/users.sql\nSELECT * FROM users;\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].file_path, "queries/users.sql")

    def test_bash_comment(self):
        text = "```bash\n# scripts/deploy.sh\necho 'deploying'\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].file_path, "scripts/deploy.sh")

    def test_fallback_does_not_match_url_substring(self):
        """'challenges.cloudflare.com' must not yield a 'challenges.c' path."""
        text = (
            "```python\n"
            "CF_INTERSTITIAL_URLS = [\n"
            '    "challenges.cloudflare.com",\n'
            "]\n"
            "```"
        )
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 0)

    def test_fallback_dotted_module_cloudflare(self):
        text = (
            "```python\n"
            "from jet.scrapers.browser import config  # see jet.cloudflare.com\n"
            "```"
        )
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 0)

    def test_fallback_still_matches_real_path(self):
        text = "```python\nsee src/utils.py for details\n```"
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].file_path, "src/utils.py")

    def test_fallback_ignores_trailing_prose(self):
        text = (
            "```python\n"
            "print(1)\n"
            "print(2)\n"
            "print(3)\n"
            "print(4)\n"
            "# see playwright_helpers.py for details\n"
            "```"
        )
        blocks = self.parser.parse(text)
        self.assertEqual(len(blocks), 0)


class TestExtractorEngine(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.engine = ExtractorEngine(base_dir=self.test_dir)
        self.engine.register_parser(FlexibleHeadingPathParser())
        self.engine.register_parser(CommentPathParser())

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_extract_and_save(self):
        text = "### **test.py**\n\n```python\nprint('saved')\n```"
        files = self.engine.extract(text)
        self.assertEqual(len(files), 1)
        saved_path = files[0]
        self.assertTrue(os.path.exists(saved_path))
        with open(saved_path, "r") as f:
            self.assertIn("print('saved')", f.read())

    def test_dry_run(self):
        engine = ExtractorEngine(base_dir=self.test_dir, dry_run=True)
        engine.register_parser(FlexibleHeadingPathParser())
        text = "### **dry.py**\n\n```python\nprint('dry')\n```"
        files = engine.extract(text)
        self.assertEqual(len(files), 1)
        self.assertFalse(os.path.exists(files[0]))

    def test_language_filtering(self):
        text = """
        ### **app.js**
        ```javascript
        console.log(1);
        ```
        ### **style.css**
        ```css
        body {}
        ```
        """
        engine = ExtractorEngine(base_dir=self.test_dir, languages=["css"])
        engine.register_parser(FlexibleHeadingPathParser())
        blocks = engine.get_blocks(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].language, "css")

    def test_exclude_language_filtering(self):
        text = """
        ### **app.js**
        ```javascript
        console.log(1);
        ```
        ### **style.css**
        ```css
        body {}
        ```
        """
        engine = ExtractorEngine(base_dir=self.test_dir, exclude_languages=["css"])
        engine.register_parser(FlexibleHeadingPathParser())
        blocks = engine.get_blocks(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].language, "javascript")

    def test_exclude_is_case_insensitive(self):
        text = "### **app.py**\n\n```Python\nprint(1)\n```"
        engine = ExtractorEngine(base_dir=self.test_dir, exclude_languages=["PYTHON"])
        engine.register_parser(FlexibleHeadingPathParser())
        self.assertEqual(len(engine.get_blocks(text)), 0)

    def test_include_and_exclude_combined(self):
        text = """
        ### **app.js**
        ```javascript
        console.log(1);
        ```
        ### **app.py**
        ```python
        print(1)
        ```
        ### **style.css**
        ```css
        body {}
        ```
        """
        engine = ExtractorEngine(
            base_dir=self.test_dir,
            languages=["javascript", "css"],
            exclude_languages=["css"],
        )
        engine.register_parser(FlexibleHeadingPathParser())
        blocks = engine.get_blocks(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].language, "javascript")

    def test_deduplication(self):
        text = """
        ### **dup.py**
        ```python
        print(1)
        ```
        ### **dup.py**
        ```python
        print(2)
        ```
        """
        blocks = self.engine.get_blocks(text)
        self.assertEqual(len(blocks), 1)
        self.assertIn("print(1)", blocks[0].code_content)


if __name__ == "__main__":
    unittest.main()
