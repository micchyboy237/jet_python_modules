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
        # File should NOT exist on disk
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

    def test_deduplication(self):
        # Same file defined twice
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
        # Should keep the first occurrence
        self.assertIn("print(1)", blocks[0].code_content)


if __name__ == "__main__":
    unittest.main()
