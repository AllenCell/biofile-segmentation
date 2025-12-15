"""Tests for .coderabbit.yaml configuration file validation.

Tests the CodeRabbit AI configuration including:
- YAML syntax and structure validation
- Required field presence
- Schema compliance
- Valid configuration values
- Tool configurations (ruff, shellcheck)
- Review and chat settings
"""

import pytest
import yaml
from pathlib import Path
from typing import Any, Dict
import requests


# =============================================================================
# Configuration File Loading Tests
# =============================================================================

@pytest.fixture
def coderabbit_config_path() -> Path:
    """Get path to .coderabbit.yaml configuration file.
    
    Returns
    -------
    Path
        Path to the .coderabbit.yaml file in repository root
    """
    # Navigate to repository root (tests directory is one level down)
    repo_root = Path(__file__).parent.parent.parent
    config_path = repo_root / ".coderabbit.yaml"
    return config_path


@pytest.fixture
def coderabbit_config(coderabbit_config_path: Path) -> Dict[str, Any]:
    """Load and parse .coderabbit.yaml configuration.
    
    Parameters
    ----------
    coderabbit_config_path : Path
        Path to configuration file
    
    Returns
    -------
    Dict[str, Any]
        Parsed YAML configuration
    """
    with open(coderabbit_config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


@pytest.mark.unit
def test_coderabbit_config_file_exists(coderabbit_config_path: Path):
    """Test that .coderabbit.yaml file exists in repository root."""
    assert coderabbit_config_path.exists(), \
        f"Configuration file not found at {coderabbit_config_path}"
    assert coderabbit_config_path.is_file(), \
        f"Path exists but is not a file: {coderabbit_config_path}"


@pytest.mark.unit
def test_coderabbit_config_valid_yaml(coderabbit_config_path: Path):
    """Test that .coderabbit.yaml contains valid YAML syntax."""
    try:
        with open(coderabbit_config_path, 'r') as f:
            config = yaml.safe_load(f)
        assert config is not None, "YAML file parsed to None"
        assert isinstance(config, dict), \
            f"Expected dict, got {type(config).__name__}"
    except yaml.YAMLError as e:
        pytest.fail(f"Invalid YAML syntax: {e}")


@pytest.mark.unit
def test_coderabbit_config_not_empty(coderabbit_config: Dict[str, Any]):
    """Test that configuration is not empty."""
    assert len(coderabbit_config) > 0, "Configuration dictionary is empty"


# =============================================================================
# Top-Level Required Fields Tests
# =============================================================================

@pytest.mark.unit
def test_coderabbit_config_has_language(coderabbit_config: Dict[str, Any]):
    """Test that 'language' field is present and valid."""
    assert 'language' in coderabbit_config, \
        "Missing required field: 'language'"
    
    language = coderabbit_config['language']
    assert isinstance(language, str), \
        f"'language' must be string, got {type(language).__name__}"
    assert len(language) > 0, "'language' cannot be empty"
    
    # Validate language format (e.g., "en-US")
    assert '-' in language or len(language) == 2, \
        f"Invalid language format: {language}"


@pytest.mark.unit
def test_coderabbit_config_has_early_access(coderabbit_config: Dict[str, Any]):
    """Test that 'early_access' field is present and is boolean."""
    assert 'early_access' in coderabbit_config, \
        "Missing required field: 'early_access'"
    
    early_access = coderabbit_config['early_access']
    assert isinstance(early_access, bool), \
        f"'early_access' must be boolean, got {type(early_access).__name__}"


@pytest.mark.unit
def test_coderabbit_config_has_reviews_section(coderabbit_config: Dict[str, Any]):
    """Test that 'reviews' section exists and is a dictionary."""
    assert 'reviews' in coderabbit_config, \
        "Missing required section: 'reviews'"
    
    reviews = coderabbit_config['reviews']
    assert isinstance(reviews, dict), \
        f"'reviews' must be dict, got {type(reviews).__name__}"
    assert len(reviews) > 0, "'reviews' section cannot be empty"


@pytest.mark.unit
def test_coderabbit_config_has_chat_section(coderabbit_config: Dict[str, Any]):
    """Test that 'chat' section exists and is a dictionary."""
    assert 'chat' in coderabbit_config, \
        "Missing required section: 'chat'"
    
    chat = coderabbit_config['chat']
    assert isinstance(chat, dict), \
        f"'chat' must be dict, got {type(chat).__name__}"


# =============================================================================
# Reviews Section Validation Tests
# =============================================================================

@pytest.mark.unit
def test_reviews_has_profile(coderabbit_config: Dict[str, Any]):
    """Test that reviews section has 'profile' field."""
    reviews = coderabbit_config['reviews']
    
    assert 'profile' in reviews, \
        "Missing required field: 'reviews.profile'"
    
    profile = reviews['profile']
    assert isinstance(profile, str), \
        f"'profile' must be string, got {type(profile).__name__}"
    
    # Validate profile is one of the known values
    valid_profiles = ['chill', 'assertive', 'pythonic', 'aggressive']
    assert profile in valid_profiles, \
        f"Invalid profile '{profile}'. Must be one of: {valid_profiles}"


@pytest.mark.unit
def test_reviews_has_boolean_flags(coderabbit_config: Dict[str, Any]):
    """Test that reviews section has required boolean configuration flags."""
    reviews = coderabbit_config['reviews']
    
    boolean_fields = [
        'request_changes_workflow',
        'high_level_summary',
        'review_status',
        'poem',
        'collapse_walkthrough'
    ]
    
    for field in boolean_fields:
        assert field in reviews, \
            f"Missing required field: 'reviews.{field}'"
        
        value = reviews[field]
        assert isinstance(value, bool), \
            f"'reviews.{field}' must be boolean, got {type(value).__name__}"


@pytest.mark.unit
def test_reviews_has_placeholder_fields(coderabbit_config: Dict[str, Any]):
    """Test that reviews section has placeholder configuration."""
    reviews = coderabbit_config['reviews']
    
    placeholder_fields = [
        'high_level_summary_placeholder',
        'auto_title_placeholder'
    ]
    
    for field in placeholder_fields:
        assert field in reviews, \
            f"Missing required field: 'reviews.{field}'"
        
        value = reviews[field]
        assert isinstance(value, str), \
            f"'reviews.{field}' must be string, got {type(value).__name__}"
        assert value.startswith('@coderabbit'), \
            f"'reviews.{field}' must start with '@coderabbit'"


@pytest.mark.unit
def test_reviews_has_path_instructions(coderabbit_config: Dict[str, Any]):
    """Test that reviews section has path_instructions configuration."""
    reviews = coderabbit_config['reviews']
    
    assert 'path_instructions' in reviews, \
        "Missing required field: 'reviews.path_instructions'"
    
    path_instructions = reviews['path_instructions']
    assert isinstance(path_instructions, list), \
        f"'path_instructions' must be list, got {type(path_instructions).__name__}"
    assert len(path_instructions) > 0, \
        "'path_instructions' cannot be empty"


@pytest.mark.unit
def test_path_instructions_structure(coderabbit_config: Dict[str, Any]):
    """Test that path_instructions entries have correct structure."""
    reviews = coderabbit_config['reviews']
    path_instructions = reviews['path_instructions']
    
    for idx, instruction in enumerate(path_instructions):
        assert isinstance(instruction, dict), \
            f"path_instructions[{idx}] must be dict, got {type(instruction).__name__}"
        
        # Check required fields
        assert 'path' in instruction, \
            f"path_instructions[{idx}] missing 'path' field"
        assert 'instructions' in instruction, \
            f"path_instructions[{idx}] missing 'instructions' field"
        
        # Validate field types
        assert isinstance(instruction['path'], str), \
            f"path_instructions[{idx}].path must be string"
        assert isinstance(instruction['instructions'], str), \
            f"path_instructions[{idx}].instructions must be string"
        assert len(instruction['instructions']) > 0, \
            f"path_instructions[{idx}].instructions cannot be empty"


@pytest.mark.unit
def test_reviews_has_default_path_instruction(coderabbit_config: Dict[str, Any]):
    """Test that there is a default path instruction for all files."""
    reviews = coderabbit_config['reviews']
    path_instructions = reviews['path_instructions']
    
    # Check for wildcard path pattern
    paths = [instr['path'] for instr in path_instructions]
    assert '**/*' in paths or '*' in paths, \
        "Should have a default path instruction for all files (e.g., '**/*')"


# =============================================================================
# Tools Configuration Tests
# =============================================================================

@pytest.mark.unit
def test_reviews_has_tools_section(coderabbit_config: Dict[str, Any]):
    """Test that reviews section has tools configuration."""
    reviews = coderabbit_config['reviews']
    
    assert 'tools' in reviews, \
        "Missing required section: 'reviews.tools'"
    
    tools = reviews['tools']
    assert isinstance(tools, dict), \
        f"'tools' must be dict, got {type(tools).__name__}"
    assert len(tools) > 0, "'tools' section cannot be empty"


@pytest.mark.unit
def test_tools_ruff_configuration(coderabbit_config: Dict[str, Any]):
    """Test that ruff tool is configured (Python linter)."""
    reviews = coderabbit_config['reviews']
    tools = reviews['tools']
    
    assert 'ruff' in tools, \
        "Missing tool configuration: 'ruff' (Python project should have ruff)"
    
    ruff_config = tools['ruff']
    assert isinstance(ruff_config, dict), \
        f"'ruff' config must be dict, got {type(ruff_config).__name__}"
    
    assert 'enabled' in ruff_config, \
        "Missing required field: 'tools.ruff.enabled'"
    assert isinstance(ruff_config['enabled'], bool), \
        "'tools.ruff.enabled' must be boolean"


@pytest.mark.unit
def test_tools_shellcheck_configuration(coderabbit_config: Dict[str, Any]):
    """Test that shellcheck tool is configured (for shell scripts)."""
    reviews = coderabbit_config['reviews']
    tools = reviews['tools']
    
    assert 'shellcheck' in tools, \
        "Missing tool configuration: 'shellcheck'"
    
    shellcheck_config = tools['shellcheck']
    assert isinstance(shellcheck_config, dict), \
        f"'shellcheck' config must be dict, got {type(shellcheck_config).__name__}"
    
    assert 'enabled' in shellcheck_config, \
        "Missing required field: 'tools.shellcheck.enabled'"
    assert isinstance(shellcheck_config['enabled'], bool), \
        "'tools.shellcheck.enabled' must be boolean"


@pytest.mark.unit
def test_tools_are_enabled(coderabbit_config: Dict[str, Any]):
    """Test that configured tools are actually enabled."""
    reviews = coderabbit_config['reviews']
    tools = reviews['tools']
    
    # At least one tool should be enabled
    enabled_tools = [
        tool_name for tool_name, config in tools.items()
        if isinstance(config, dict) and config.get('enabled', False)
    ]
    
    assert len(enabled_tools) > 0, \
        "At least one tool should be enabled in the configuration"


# =============================================================================
# Chat Section Validation Tests
# =============================================================================

@pytest.mark.unit
def test_chat_has_auto_reply(coderabbit_config: Dict[str, Any]):
    """Test that chat section has auto_reply configuration."""
    chat = coderabbit_config['chat']
    
    assert 'auto_reply' in chat, \
        "Missing required field: 'chat.auto_reply'"
    
    auto_reply = chat['auto_reply']
    assert isinstance(auto_reply, bool), \
        f"'chat.auto_reply' must be boolean, got {type(auto_reply).__name__}"


# =============================================================================
# Schema Validation Tests
# =============================================================================

@pytest.mark.integration
@pytest.mark.slow
def test_config_matches_schema_structure():
    """Test that config structure generally matches expected CodeRabbit schema.
    
    This is a high-level structural validation test.
    """
    repo_root = Path(__file__).parent.parent.parent
    config_path = repo_root / ".coderabbit.yaml"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Expected top-level keys based on schema
    expected_top_level = ['language', 'early_access', 'reviews', 'chat']
    
    for key in expected_top_level:
        assert key in config, \
            f"Missing expected top-level key: '{key}'"
    
    # Check no unexpected top-level keys
    unexpected_keys = set(config.keys()) - set(expected_top_level)
    assert len(unexpected_keys) == 0, \
        f"Unexpected top-level keys found: {unexpected_keys}"


@pytest.mark.unit
def test_config_file_has_schema_reference(coderabbit_config_path: Path):
    """Test that config file references the official schema."""
    with open(coderabbit_config_path, 'r') as f:
        first_line = f.readline().strip()
    
    assert 'yaml-language-server' in first_line.lower(), \
        "Config file should reference yaml-language-server schema"
    assert 'schema' in first_line.lower(), \
        "First line should contain schema reference"
    assert 'coderabbit.ai' in first_line.lower(), \
        "Schema should point to coderabbit.ai domain"


# =============================================================================
# Value Validation Tests
# =============================================================================

@pytest.mark.unit
def test_language_is_english(coderabbit_config: Dict[str, Any]):
    """Test that language is set to English (en-US)."""
    language = coderabbit_config['language']
    assert language.startswith('en'), \
        f"Language should be English variant, got: {language}"


@pytest.mark.unit
def test_early_access_is_false(coderabbit_config: Dict[str, Any]):
    """Test that early_access is disabled (stable configuration)."""
    early_access = coderabbit_config['early_access']
    assert early_access is False, \
        "early_access should be False for stable operation"


@pytest.mark.unit
def test_profile_is_chill(coderabbit_config: Dict[str, Any]):
    """Test that review profile is set to 'chill'."""
    reviews = coderabbit_config['reviews']
    profile = reviews['profile']
    assert profile == 'chill', \
        f"Profile should be 'chill', got: {profile}"


@pytest.mark.unit
def test_request_changes_workflow_disabled(coderabbit_config: Dict[str, Any]):
    """Test that request_changes_workflow is disabled."""
    reviews = coderabbit_config['reviews']
    request_changes = reviews['request_changes_workflow']
    assert request_changes is False, \
        "request_changes_workflow should be False"


@pytest.mark.unit
def test_high_level_summary_enabled(coderabbit_config: Dict[str, Any]):
    """Test that high_level_summary is enabled."""
    reviews = coderabbit_config['reviews']
    high_level_summary = reviews['high_level_summary']
    assert high_level_summary is True, \
        "high_level_summary should be True for better PR overviews"


@pytest.mark.unit
def test_review_status_enabled(coderabbit_config: Dict[str, Any]):
    """Test that review_status is enabled."""
    reviews = coderabbit_config['reviews']
    review_status = reviews['review_status']
    assert review_status is True, \
        "review_status should be True to show review completion status"


@pytest.mark.unit
def test_poem_disabled(coderabbit_config: Dict[str, Any]):
    """Test that poem generation is disabled."""
    reviews = coderabbit_config['reviews']
    poem = reviews['poem']
    assert poem is False, \
        "poem should be False for professional reviews"


@pytest.mark.unit
def test_collapse_walkthrough_disabled(coderabbit_config: Dict[str, Any]):
    """Test that collapse_walkthrough is disabled (walkthroughs visible)."""
    reviews = coderabbit_config['reviews']
    collapse_walkthrough = reviews['collapse_walkthrough']
    assert collapse_walkthrough is False, \
        "collapse_walkthrough should be False to keep walkthroughs visible"


@pytest.mark.unit
def test_chat_auto_reply_enabled(coderabbit_config: Dict[str, Any]):
    """Test that chat auto_reply is enabled."""
    chat = coderabbit_config['chat']
    auto_reply = chat['auto_reply']
    assert auto_reply is True, \
        "chat.auto_reply should be True for interactive responses"


# =============================================================================
# Integration Tests
# =============================================================================

@pytest.mark.integration
def test_ruff_tool_enabled_for_python_project(coderabbit_config: Dict[str, Any]):
    """Test that ruff is enabled (this is a Python project)."""
    reviews = coderabbit_config['reviews']
    tools = reviews['tools']
    
    assert 'ruff' in tools, "Ruff should be configured for Python projects"
    assert tools['ruff']['enabled'] is True, \
        "Ruff should be enabled for Python linting"


@pytest.mark.integration
def test_shellcheck_tool_enabled(coderabbit_config: Dict[str, Any]):
    """Test that shellcheck is enabled (project has shell scripts)."""
    reviews = coderabbit_config['reviews']
    tools = reviews['tools']
    
    assert 'shellcheck' in tools, "Shellcheck should be configured"
    assert tools['shellcheck']['enabled'] is True, \
        "Shellcheck should be enabled for shell script validation"


@pytest.mark.integration
def test_path_instructions_cover_all_files(coderabbit_config: Dict[str, Any]):
    """Test that path instructions include a catch-all pattern."""
    reviews = coderabbit_config['reviews']
    path_instructions = reviews['path_instructions']
    
    # Find the default/catch-all instruction
    default_instruction = None
    for instr in path_instructions:
        if instr['path'] == '**/*':
            default_instruction = instr
            break
    
    assert default_instruction is not None, \
        "Should have a catch-all path instruction ('**/*')"
    
    assert len(default_instruction['instructions']) > 0, \
        "Catch-all instruction should have meaningful content"


@pytest.mark.unit
def test_default_instruction_mentions_best_practices(coderabbit_config: Dict[str, Any]):
    """Test that default instruction mentions code review best practices."""
    reviews = coderabbit_config['reviews']
    path_instructions = reviews['path_instructions']
    
    # Find the default instruction
    default_instruction = None
    for instr in path_instructions:
        if instr['path'] == '**/*':
            default_instruction = instr['instructions'].lower()
            break
    
    assert default_instruction is not None, "Should have default instruction"
    
    # Check for key review aspects
    review_keywords = ['review', 'correctness', 'performance', 'best practices']
    found_keywords = [kw for kw in review_keywords if kw in default_instruction]
    
    assert len(found_keywords) >= 2, \
        f"Default instruction should mention multiple review aspects. Found: {found_keywords}"


# =============================================================================
# Edge Case Tests
# =============================================================================

@pytest.mark.unit
def test_no_duplicate_path_patterns(coderabbit_config: Dict[str, Any]):
    """Test that there are no duplicate path patterns in path_instructions."""
    reviews = coderabbit_config['reviews']
    path_instructions = reviews['path_instructions']
    
    paths = [instr['path'] for instr in path_instructions]
    unique_paths = set(paths)
    
    assert len(paths) == len(unique_paths), \
        f"Found duplicate path patterns: {[p for p in paths if paths.count(p) > 1]}"


@pytest.mark.unit
def test_config_values_are_not_null(coderabbit_config: Dict[str, Any]):
    """Test that no critical configuration values are null/None."""
    # Check top-level
    assert coderabbit_config['language'] is not None
    assert coderabbit_config['early_access'] is not None
    assert coderabbit_config['reviews'] is not None
    assert coderabbit_config['chat'] is not None
    
    # Check reviews section
    reviews = coderabbit_config['reviews']
    assert reviews['profile'] is not None
    assert reviews['path_instructions'] is not None
    assert reviews['tools'] is not None
    
    # Check chat section
    chat = coderabbit_config['chat']
    assert chat['auto_reply'] is not None


@pytest.mark.unit
def test_placeholder_strings_not_empty(coderabbit_config: Dict[str, Any]):
    """Test that placeholder strings are not empty."""
    reviews = coderabbit_config['reviews']
    
    assert len(reviews['high_level_summary_placeholder']) > 0, \
        "high_level_summary_placeholder cannot be empty"
    assert len(reviews['auto_title_placeholder']) > 0, \
        "auto_title_placeholder cannot be empty"


@pytest.mark.unit
def test_config_file_size_reasonable(coderabbit_config_path: Path):
    """Test that config file size is reasonable (not too large)."""
    file_size = coderabbit_config_path.stat().st_size
    
    # Config file should be under 10KB
    assert file_size < 10 * 1024, \
        f"Config file is too large: {file_size} bytes (max 10KB)"
    
    # Config file should not be empty
    assert file_size > 0, "Config file is empty"


@pytest.mark.unit
def test_yaml_is_properly_indented(coderabbit_config_path: Path):
    """Test that YAML file uses consistent indentation."""
    with open(coderabbit_config_path, 'r') as f:
        lines = f.readlines()
    
    # Skip empty lines and comments
    content_lines = [
        line for line in lines 
        if line.strip() and not line.strip().startswith('#')
    ]
    
    # Check that indentation is consistent (2 spaces)
    for line in content_lines:
        if line.startswith(' '):
            leading_spaces = len(line) - len(line.lstrip())
            assert leading_spaces % 2 == 0, \
                f"Inconsistent indentation (not multiple of 2): {repr(line)}"