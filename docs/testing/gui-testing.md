# GUI Testing Guide

Complete guide to testing the Streamlit user interface with our hybrid approach combining **Streamlit AppTest** and **Selenium**.

## Why Hybrid Testing?

BFS2 uses a **hybrid GUI testing strategy** that combines two complementary tools:

```mermaid
graph TB
    A[GUI Testing Need] --> B{What to test?}
    B -->|Widget Logic| C[Streamlit AppTest]
    B -->|Browser Behavior| D[Selenium WebDriver]
    B -->|Complete Workflow| E[Both Tools]

    C --> F[Fast, Precise]
    D --> G[Realistic, Visual]
    E --> H[Comprehensive Coverage]

    style C fill:#90EE90
    style D fill:#87CEEB
    style E fill:#FFD700
```

### Tool Comparison

| Aspect | Streamlit AppTest | Selenium |
|--------|-------------------|----------|
| **Speed** |  Fast (~400ms/test) |  Slow (~5s/test) |
| **Browser** |  No browser needed |  Real browser |
| **Setup** |  Simple |  Requires WebDriver |
| **Debugging** |  Easy |  Complex |
| **Widget Testing** |  Excellent |  Limited |
| **Visual Testing** |  Not supported |  Screenshots |
| **File Uploads** |  Mocked |  Real files |
| **Network Requests** |  Mocked |  Real |

---

## Streamlit AppTest

### When to Use

**Best for:**
-  Widget state changes
-  Form submissions
-  Session state mutations
-  Parameter validation
-  Fast iteration during development

**Not suitable for:**
-  Visual layout testing
-  Browser-specific behavior
-  File upload workflows
-  Network request testing

### Installation

```bash
# Included in streamlit >= 1.28.0
uv pip install --system streamlit>=1.28.0

# Or with dev dependencies
uv pip install --system -r install/requirements/requirements-dev.txt
```

### Basic Usage

```python
from streamlit.testing.v1 import AppTest

def test_app_loads():
    """Test that app loads without errors."""
    at = AppTest.from_file("BFS.py")
    at.run()

    # App should run successfully
    assert not at.exception
```

### Widget Interaction

#### Text Input

```python
def test_text_input_widget():
    """Test text input widget."""
    at = AppTest.from_file("BFS.py")
    at.run()

    # Get text input by label or key
    channel_input = at.text_input("denoise_channels")

    # Set value
    channel_input.set_value("0,1")

    # Re-run app
    at.run()

    # Verify session state updated
    assert at.session_state.denoise_channels == "0,1"
```

#### Number Input

```python
def test_number_input():
    """Test number input widget."""
    at = AppTest.from_file("BFS.py")
    at.run()

    # Set worker count
    at.number_input("seg_workers").set_value(8)
    at.run()

    assert at.session_state.seg_workers == 8
```

#### Selectbox

```python
def test_selectbox():
    """Test selectbox widget."""
    at = AppTest.from_file("BFS.py")
    at.run()

    # Select denoise method
    at.selectbox("denoise_method").select("Constant Rescaling")
    at.run()

    assert at.session_state.denoise_method == "Constant Rescaling"
```

#### Button Click

```python
def test_button_click():
    """Test button click triggers action."""
    at = AppTest.from_file("BFS.py")
    at.run()

    # Click run button
    at.button("Run Pipeline").click()
    at.run()

    # Verify action was triggered
    assert at.session_state.pipeline_running is True
```

### Form Submission

```python
def test_form_submission():
    """Test parameter form submission."""
    at = AppTest.from_file("BFS.py")
    at.run()

    # Fill form fields
    at.text_input("raw_path").set_value("/path/to/data.nd2")
    at.number_input("seg_workers").set_value(6)
    at.selectbox("seg_method").select("2d_stitched")

    # Submit form
    at.button("Save Parameters").click()
    at.run()

    # Verify parameters saved
    assert at.session_state.raw_path == "/path/to/data.nd2"
    assert at.session_state.seg_workers == 6
```

### Session State Testing

```python
def test_session_state_mutations():
    """Test session state changes."""
    at = AppTest.from_file("BFS.py")
    at.run()

    # Initial state
    assert "current_step" not in at.session_state

    # Trigger state change
    at.button("Next Step").click()
    at.run()

    # Verify state updated
    assert at.session_state.current_step == "denoise"
```

### Error Handling

```python
def test_error_display():
    """Test error message display."""
    at = AppTest.from_file("BFS.py")
    at.run()

    # Trigger error (missing required field)
    at.text_input("raw_path").set_value("")
    at.button("Run Pipeline").click()
    at.run()

    # Check for error message
    assert len(at.error) > 0
    assert "raw_path is required" in str(at.error[0])
```

### Complete AppTest Example

```python
@pytest.mark.gui
def test_complete_parameter_workflow():
    """Test complete parameter configuration workflow."""
    at = AppTest.from_file("BFS.py")
    at.run()

    # Step 1: Load parameters from CSV
    at.text_input("params_csv_path").set_value("tests/data/params.csv")
    at.button("Load Parameters").click()
    at.run()

    # Verify parameters loaded
    assert at.session_state.denoise_enabled == "True"

    # Step 2: Modify parameters
    at.number_input("denoise_max_workers").set_value(8)
    at.text_input("denoise_channels").set_value("0,1")

    # Step 3: Save parameters
    at.button("Save Parameters").click()
    at.run()

    # Verify parameters saved
    assert at.session_state.denoise_max_workers == 8
    assert at.session_state.denoise_channels == "0,1"

    # Step 4: Verify no errors
    assert not at.exception
    assert len(at.error) == 0
```

**[GIF PLACEHOLDER: Streamlit AppTest executing widget tests]**

---

## Selenium WebDriver

### When to Use

**Best for:**
-  Full browser workflows
-  Visual regression testing
-  File upload testing
-  Network request testing
-  Screenshot comparison

**Not suitable for:**
-  Fast unit testing
-  CI without browser support
-  Simple widget testing

### Installation

```bash
# Install Selenium
pip install selenium

# Install WebDriver
# Chrome
pip install webdriver-manager

# Or download manually:
# Chrome: https://chromedriver.chromium.org/
# Firefox: https://github.com/mozilla/geckodriver/releases
```

### Basic Setup

```python
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import subprocess
import time

@pytest.fixture
def streamlit_server():
    """Start Streamlit server for testing."""
    # Start server
    process = subprocess.Popen(
        ["streamlit", "run", "BFS.py", "--server.port=8501"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )

    # Wait for server to start
    time.sleep(5)

    yield "http://localhost:8501"

    # Cleanup
    process.terminate()
    process.wait()

@pytest.fixture
def browser():
    """Create browser instance."""
    options = webdriver.ChromeOptions()
    options.add_argument("--headless")  # Run without GUI
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")

    driver = webdriver.Chrome(options=options)
    driver.implicitly_wait(10)

    yield driver

    driver.quit()
```

### Browser Interaction

#### Navigate and Click

```python
@pytest.mark.gui
@pytest.mark.slow
def test_button_click_browser(streamlit_server, browser):
    """Test button click in real browser."""
    browser.get(streamlit_server)

    # Wait for page load
    WebDriverWait(browser, 10).until(
        EC.presence_of_element_located((By.TAG_NAME, "button"))
    )

    # Click button
    button = browser.find_element(By.XPATH, "//button[text()='Run Pipeline']")
    button.click()

    # Wait for result
    WebDriverWait(browser, 10).until(
        EC.presence_of_element_located((By.CLASS_NAME, "success-message"))
    )

    # Verify success message
    success = browser.find_element(By.CLASS_NAME, "success-message")
    assert "Pipeline completed" in success.text
```

#### File Upload

```python
@pytest.mark.gui
@pytest.mark.slow
def test_file_upload(streamlit_server, browser, tmp_path):
    """Test file upload widget."""
    browser.get(streamlit_server)

    # Create test file
    test_file = tmp_path / "test.nd2"
    test_file.write_bytes(b"test data")

    # Find file input
    file_input = browser.find_element(By.CSS_SELECTOR, "input[type='file']")

    # Upload file
    file_input.send_keys(str(test_file.absolute()))

    # Wait for upload confirmation
    WebDriverWait(browser, 10).until(
        EC.presence_of_element_located((By.CLASS_NAME, "file-uploaded"))
    )

    # Verify file name displayed
    filename_elem = browser.find_element(By.CLASS_NAME, "uploaded-filename")
    assert "test.nd2" in filename_elem.text
```

#### Form Filling

```python
@pytest.mark.gui
@pytest.mark.slow
def test_parameter_form_browser(streamlit_server, browser):
    """Test filling parameter form in browser."""
    browser.get(streamlit_server)

    # Fill text input
    channel_input = browser.find_element(By.CSS_SELECTOR, "input[aria-label='denoise_channels']")
    channel_input.clear()
    channel_input.send_keys("0,1")

    # Fill number input
    workers_input = browser.find_element(By.CSS_SELECTOR, "input[aria-label='seg_workers']")
    workers_input.clear()
    workers_input.send_keys("8")

    # Select from dropdown
    method_select = browser.find_element(By.CSS_SELECTOR, "select[aria-label='seg_method']")
    method_select.click()
    option = browser.find_element(By.XPATH, "//option[text()='2d_stitched']")
    option.click()

    # Submit form
    submit_button = browser.find_element(By.XPATH, "//button[text()='Save Parameters']")
    submit_button.click()

    # Wait for success message
    WebDriverWait(browser, 10).until(
        EC.presence_of_element_located((By.CLASS_NAME, "success"))
    )
```

#### Screenshot Testing

```python
@pytest.mark.gui
@pytest.mark.slow
def test_visual_regression(streamlit_server, browser, tmp_path):
    """Test visual layout with screenshots."""
    browser.get(streamlit_server)

    # Wait for page load
    WebDriverWait(browser, 10).until(
        EC.presence_of_element_located((By.CLASS_NAME, "main"))
    )

    # Take screenshot
    screenshot_path = tmp_path / "app_screenshot.png"
    browser.save_screenshot(str(screenshot_path))

    # Compare with baseline (using imagehash or similar)
    assert screenshot_path.exists()
    assert screenshot_path.stat().st_size > 1000  # Not empty
```

**[VIDEO PLACEHOLDER: Selenium automating full pipeline workflow]**

---

## Hybrid Testing Strategy

### Decision Matrix

Use this flowchart to choose the right tool:

```mermaid
graph TD
    A[Need GUI Test?] --> B{What are you testing?}
    B -->|Widget state/logic| C[Use AppTest]
    B -->|Form validation| C
    B -->|Session state| C
    B -->|File upload workflow| D[Use Selenium]
    B -->|Visual layout| D
    B -->|Browser behavior| D
    B -->|Complete user journey| E[Use Both]

    C --> F[Fast, isolated test]
    D --> G[Slow, comprehensive test]
    E --> H[Best coverage]

    style C fill:#90EE90
    style D fill:#87CEEB
    style E fill:#FFD700
```

### Example Test Suite Structure

```
tests/test_gui/
├── conftest.py                   # Shared fixtures
├── test_widgets_apptest.py       # Fast widget tests (AppTest)
├── test_forms_apptest.py         # Form logic tests (AppTest)
├── test_workflow_selenium.py     # E2E workflows (Selenium)
└── test_visual_selenium.py       # Visual regression (Selenium)
```

### Combined Example

```python
@pytest.mark.gui
class TestParameterWorkflow:
    """Test parameter workflow with both tools."""

    def test_widget_logic_apptest(self):
        """Test widget logic (fast, AppTest)."""
        at = AppTest.from_file("BFS.py")
        at.run()

        # Test parameter validation
        at.number_input("seg_workers").set_value(0)  # Invalid
        at.run()

        # Should show error
        assert len(at.error) > 0

    @pytest.mark.slow
    def test_full_workflow_selenium(self, streamlit_server, browser):
        """Test complete workflow (comprehensive, Selenium)."""
        browser.get(streamlit_server)

        # Upload file
        file_input = browser.find_element(By.CSS_SELECTOR, "input[type='file']")
        file_input.send_keys("/path/to/test.nd2")

        # Configure parameters
        # ... fill form ...

        # Run pipeline
        browser.find_element(By.XPATH, "//button[text()='Run Pipeline']").click()

        # Verify completion
        WebDriverWait(browser, 300).until(  # 5 minute timeout
            EC.presence_of_element_located((By.CLASS_NAME, "pipeline-complete"))
        )
```

---

## Best Practices

### AppTest

 **DO:**
- Test widget logic and state changes
- Use for fast iteration during development
- Mock expensive operations
- Test error handling

 **DON'T:**
- Test visual layout
- Test browser-specific behavior
- Use for file upload testing
- Test external integrations

### Selenium

 **DO:**
- Test complete user workflows
- Take screenshots for visual regression
- Test file uploads and downloads
- Use headless mode in CI

 **DON'T:**
- Use for simple widget testing
- Run without cleanup (always quit driver)
- Hardcode wait times (use WebDriverWait)
- Skip error handling

---

## Troubleshooting

### AppTest Issues

**Problem:** `AppTest.from_file()` fails with import error

**Solution:**
```python
# Ensure streamlit is up to date
pip install --upgrade streamlit>=1.28.0

# Check that app runs manually
streamlit run BFS.py
```

**Problem:** Session state not updating

**Solution:**
```python
# Always call at.run() after widget changes
at.text_input("field").set_value("value")
at.run()  # Required!
```

### Selenium Issues

**Problem:** WebDriver not found

**Solution:**
```bash
# Install webdriver-manager
pip install webdriver-manager

# Use in code:
from webdriver_manager.chrome import ChromeDriverManager
driver = webdriver.Chrome(ChromeDriverManager().install())
```

**Problem:** Element not found

**Solution:**
```python
# Use explicit waits instead of implicit
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

element = WebDriverWait(driver, 10).until(
    EC.presence_of_element_located((By.ID, "element-id"))
)
```

**Problem:** Tests hang in CI

**Solution:**
```python
# Use headless mode
options = webdriver.ChromeOptions()
options.add_argument("--headless")
options.add_argument("--no-sandbox")
options.add_argument("--disable-dev-shm-usage")
driver = webdriver.Chrome(options=options)
```

---

## Next Steps

- See [Examples](examples.md) for more code templates
- Check [Running Tests](running-tests.md) for execution commands
- Review [Troubleshooting](troubleshooting.md) for common issues
- Read [Writing Tests](writing-tests.md) for contribution guidelines
