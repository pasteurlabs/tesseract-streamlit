import ast
import contextlib
import math
import random
import types
import typing
from pathlib import Path

import numpy as np
import orjson
import pytest
import pyvista as pv
import tesseract_core
from jinja2 import Environment, FileSystemLoader
from streamlit.testing.v1 import AppTest

from tesseract_streamlit import parse

PACKAGE_DIR = Path(__file__).parent.parent / "tesseract_streamlit"

PARENT_DIR = Path(__file__).parent


# Testing UDF routines:
# =====================
sample_doc_topline = "This is the first line."
sample_description = """
This is a description for the sample function.

Here is more text with a blank line above.

The three laws of robotics are:
1. a robot may not injure a human being or allow a human to come to harm
2. a robot must obey human orders unless it conflicts with the first law
3. a robot must protect its own existence as long as it does not
   conflict with the first two laws
""".strip()


def sample_func(inputs):
    """This is the first line.

    This is a description for the sample function.

    Here is more text with a blank line above.

    The three laws of robotics are:
    1. a robot may not injure a human being or allow a human to come to harm
    2. a robot must obey human orders unless it conflicts with the first law
    3. a robot must protect its own existence as long as it does not
       conflict with the first two laws
    """


def test_func_description() -> None:
    description = parse._describe_func(sample_func)
    assert description["name"] == "sample_func", "Incorrect function name extracted"
    assert description["title"] == sample_doc_topline, (
        "Incorrect docstring top line extracted"
    )
    assert description["docs"] == sample_description, (
        "Incorrect description extracted from the docstring"
    )
    assert description["backend"] == "builtin", "Incorrect plotting back-end"
    sample_func.__annotations__["return"] = pv.Plotter
    description = parse._describe_func(sample_func)
    assert description["backend"] == "pyvista", "Incorrect plotting back-end"


def _udf_message(params: typing.Literal["input", "output", "both"]) -> str:
    return f"Not correctly registering {params=} functions"


def _udf_names(udfs: list[parse.FuncDescription]) -> set[str]:
    return {udf["name"] for udf in udfs}


def test_udf_register() -> None:
    with pytest.warns(
        parse.UserDefinedFunctionWarning,
        match="Function 'gaussian' does not have a docstring.",
    ):
        udf_register = parse._register_udfs(PARENT_DIR / "mock_udfs.py")
    in_names = _udf_names(udf_register["inputs"])
    in_expected = {"polynomial_power", "cheby_polynomial"}
    assert in_names == in_expected, _udf_message("input")
    out_names = _udf_names(udf_register["outputs"])
    out_expected = {"gaussian"}
    assert out_names == out_expected, _udf_message("output")
    both_names = _udf_names(udf_register["both"])
    both_expected = set()
    assert both_names == both_expected, _udf_message("both")


def test_udf_exception() -> None:
    with pytest.raises(
        parse.UserDefinedFunctionError,
        match="not_a_plotting_func has parameters",
    ):
        parse._register_udfs(PARENT_DIR / "bad_udfs.py")


def test_needs_pyvista(mock_udf_reg: parse.UdfRegister) -> None:
    assert not parse._needs_pyvista(mock_udf_reg), (
        "False positive detecting PyVista dependency."
    )
    group = random.choice(list(mock_udf_reg.values()))
    func_descr = random.choice(group)
    func_descr["backend"] = "pyvista"
    assert parse._needs_pyvista(mock_udf_reg), (
        "False negative detecting PyVista dependency."
    )


def test_schema_parse(mock_schema: bytes, mock_schema_fields: bytes) -> None:
    # parse the mock OAS to get the input fields
    schema_data = orjson.loads(mock_schema)
    mock_input_fields = parse._simplify_schema(parse._input_schema(schema_data))
    # check that the input fields match the pre-computed values
    precomputed_fields = orjson.loads(mock_schema_fields)
    assert mock_input_fields == precomputed_fields, (
        "Parsed OAS does not match correct pre-computed field structure."
    )


def test_metadata_extract(mock_schema: bytes) -> None:
    metadata, _ = parse._parse_tesseract_oas(mock_schema)
    reference_vals = {
        "title": "goodbyeworld",
        "version": "1.0.0",
        "description": (
            "Apply the Tesseract to the input data.\n\n"
            "Greet a person whose name is given as input."
        ),
    }
    for key, val in reference_vals.items():
        message = f"Tesseract {key} incorrectly extracted."
        assert val == metadata[key], message


@pytest.mark.parametrize(
    "url, expected",
    [
        ("localhost:8000", "http://localhost:8000"),
        ("127.0.0.1:8000", "http://127.0.0.1:8000"),
        ("https://example.com:8000", "https://example.com:8000"),
    ],
)
def test_url_without_scheme(
    url: str, expected: str, mock_schema: bytes, monkeypatch
) -> None:
    requested = []

    def fake_get(request_url, *args, **kwargs):
        requested.append(request_url)
        return types.SimpleNamespace(content=mock_schema)

    monkeypatch.setattr(parse.requests, "get", fake_get)
    template_data = parse.extract_template_data(url, None, True)
    assert requested == [f"{expected}/openapi.json"]
    assert template_data["url"] == expected


@pytest.mark.parametrize("url", ["http://localhost:8000/", "localhost:8000//"])
def test_url_with_trailing_slash(url: str, mock_schema: bytes, monkeypatch) -> None:
    requested = []

    def fake_get(request_url, *args, **kwargs):
        requested.append(request_url)
        return types.SimpleNamespace(content=mock_schema)

    monkeypatch.setattr(parse.requests, "get", fake_get)
    template_data = parse.extract_template_data(url, None, True)
    assert requested == ["http://localhost:8000/openapi.json"]
    assert template_data["url"] == "http://localhost:8000"


def test_newline_in_field_description() -> None:
    """Descriptions with newlines must not produce invalid Python (GH-87)."""
    env = Environment(
        loader=FileSystemLoader(str(PACKAGE_DIR)),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = env.get_template("templates/template.j2")
    schema = [
        parse.JinjaField(
            container="container_foo",
            parent_container="st",
            uid="foo",
            stem="foo",
            key="foo",
            type="array",
            title="Foo",
            description="first line\nsecond line",
            number_constraints={},
        ),
    ]
    rendered = template.render(
        schema=schema,
        metadata={"title": "T", "version": "0", "description": "d"},
        url="http://localhost:0",
        needs_pyvista=False,
        udfs=None,
        udf_defs=None,
        test=True,
        favicon_path="icon.png",
    )
    # The rendered code must be valid Python — this was the bug in GH-87
    ast.parse(rendered)


def test_blank_required_number_blocks_submission(monkeypatch) -> None:
    env = Environment(
        loader=FileSystemLoader(str(PACKAGE_DIR)),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = env.get_template("templates/template.j2")
    schema = [
        parse._input_to_jinja(
            parse._format_field(key, {"type": kind}, [], True, required_keys={key})
        )
        for key, kind in [
            ("weight", "number"),
            ("count", "integer"),
            ("name", "string"),
            ("flag", "boolean"),
        ]
    ]
    rendered = template.render(
        schema=schema,
        metadata={"title": "T", "version": "0", "description": "d"},
        url="http://localhost:0",
        needs_pyvista=False,
        udfs=None,
        udf_defs=None,
        test=True,
        favicon_path="icon.png",
    )
    sent = []

    class FakeTesseract:
        def apply(self, inputs):
            sent.append(inputs)
            return {}

    monkeypatch.setattr(
        tesseract_core.Tesseract,
        "from_url",
        classmethod(lambda cls, url: contextlib.nullcontext(FakeTesseract())),
    )
    app = AppTest.from_string(rendered, default_timeout=10)
    app.run()
    app.button[0].click().run()
    assert not app.exception
    assert sent == []
    assert "**Weight**, **Count**, **Name**" in app.error[0].value
    assert "Flag" not in app.error[0].value


def test_blank_optional_array_left_out_of_inputs(monkeypatch) -> None:
    env = Environment(
        loader=FileSystemLoader(str(PACKAGE_DIR)),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = env.get_template("templates/template.j2")
    array_field = {
        "type": "object",
        "default": [1.0, 2.0],
        "properties": {
            "object_type": {"type": "string", "const": "array"},
            "shape": {
                "type": "array",
                "prefixItems": [{"type": "integer"}],
                "minItems": 1,
                "maxItems": 1,
            },
            "dtype": {"type": "string", "examples": ["float64"]},
            "data": {},
        },
    }
    schema = [
        parse._input_to_jinja(parse._format_field("arr", array_field, [], True)),
        parse._input_to_jinja(
            parse._format_field(
                "name", {"type": "string"}, [], True, required_keys={"name"}
            )
        ),
    ]
    rendered = template.render(
        schema=schema,
        metadata={"title": "T", "version": "0", "description": "d"},
        url="http://localhost:0",
        needs_pyvista=False,
        udfs=None,
        udf_defs=None,
        test=True,
        favicon_path="icon.png",
    )
    sent = []

    class FakeTesseract:
        def apply(self, inputs):
            sent.append(inputs)
            return {}

    monkeypatch.setattr(
        tesseract_core.Tesseract,
        "from_url",
        classmethod(lambda cls, url: contextlib.nullcontext(FakeTesseract())),
    )
    app = AppTest.from_string(rendered, default_timeout=10)
    app.run()
    app.text_input(key="int.name").set_value("Ada")
    app.button[0].click().run()
    assert sent == [{"name": "Ada"}]


def test_dict_input(monkeypatch) -> None:
    """``dict[str, int]`` is published as an object with ``additionalProperties``."""
    env = Environment(
        loader=FileSystemLoader(str(PACKAGE_DIR)),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = env.get_template("templates/template.j2")
    dict_field = {"additionalProperties": {"type": "integer"}, "type": "object"}
    schema = [
        parse._input_to_jinja(
            parse._format_field(
                "counts", dict_field, [], True, required_keys={"counts"}
            )
        ),
        parse._input_to_jinja(
            parse._format_field("extra", {**dict_field, "default": {"b": 2}}, [], True)
        ),
    ]
    rendered = template.render(
        schema=schema,
        metadata={"title": "T", "version": "0", "description": "d"},
        url="http://localhost:0",
        needs_pyvista=False,
        udfs=None,
        udf_defs=None,
        test=True,
        favicon_path="icon.png",
    )
    sent = []

    class FakeTesseract:
        def apply(self, inputs):
            sent.append(inputs)
            return {}

    monkeypatch.setattr(
        tesseract_core.Tesseract,
        "from_url",
        classmethod(lambda cls, url: contextlib.nullcontext(FakeTesseract())),
    )
    app = AppTest.from_string(rendered, default_timeout=10)
    app.run()
    app.button[0].click().run()
    assert not app.exception
    assert "**Counts**" in app.error[0].value
    app.text_area(key="textarea.counts").set_value('{"a": 1}')
    app.button[0].click().run()
    assert not app.error, [e.value for e in app.error]
    assert not app.exception
    assert sent == [{"counts": {"a": 1}}]


@pytest.mark.parametrize("key", ["layer1.weight", "0"])
def test_scalar_output_under_any_dict_key(key: str, monkeypatch) -> None:
    env = Environment(
        loader=FileSystemLoader(str(PACKAGE_DIR)),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = env.get_template("templates/template.j2")
    rendered = template.render(
        schema=[],
        metadata={"title": "T", "version": "0", "description": "d"},
        url="http://localhost:0",
        needs_pyvista=False,
        udfs=None,
        udf_defs=None,
        test=True,
        favicon_path="icon.png",
    )

    class FakeTesseract:
        def apply(self, inputs):
            return {"scores": {key: np.array(1.5), "all": [np.array(2.5)]}}

    monkeypatch.setattr(
        tesseract_core.Tesseract,
        "from_url",
        classmethod(lambda cls, url: contextlib.nullcontext(FakeTesseract())),
    )
    app = AppTest.from_string(rendered, default_timeout=10)
    app.run()
    app.button[0].click().run()
    assert not app.exception
    assert orjson.loads(app.json[1].value) == {"scores": {key: 1.5, "all": [2.5]}}


@pytest.mark.parametrize(
    "description",
    ['The "x" coordinate', r"Angle \theta, read from C:\xdata", 'a "b"\nc \\ d'],
)
def test_quotes_and_backslashes_in_description(description: str) -> None:
    env = Environment(
        loader=FileSystemLoader(str(PACKAGE_DIR)),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = env.get_template("templates/template.j2")
    schema = [
        parse.JinjaField(
            container="container_foo",
            parent_container="st",
            uid="foo",
            stem="foo",
            key="foo",
            type="array",
            title="Foo",
            description=description,
            number_constraints={},
        ),
    ]
    rendered = template.render(
        schema=schema,
        metadata={"title": "T", "version": "0", "description": description},
        url="http://localhost:0",
        needs_pyvista=False,
        udfs=None,
        udf_defs=None,
        test=True,
        favicon_path="icon.png",
    )
    strings = {
        node.value
        for node in ast.walk(ast.parse(rendered))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert description.replace("\n", " ") in strings


@pytest.mark.parametrize("text", ['The "x" file', r"C:\xdata\theta"])
def test_quotes_and_backslashes_in_titles_and_defaults(text: str) -> None:
    env = Environment(
        loader=FileSystemLoader(str(PACKAGE_DIR)),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = env.get_template("templates/template.j2")
    schema = [
        parse.JinjaField(
            container="container_foo",
            parent_container="st",
            uid="foo",
            stem="foo",
            key="foo",
            type="string",
            title=text,
            description="d",
            default=text,
            number_constraints={},
        ),
    ]
    udf = parse.FuncDescription(name="plot", title=text, docs="", backend="builtin")
    rendered = template.render(
        schema=schema,
        metadata={"title": text, "version": "0", "description": "d"},
        url="http://localhost:0",
        needs_pyvista=False,
        udfs={"inputs": [udf], "outputs": [], "both": []},
        udf_defs=None,
        test=True,
        favicon_path="icon.png",
    )
    strings = {
        node.value
        for node in ast.walk(ast.parse(rendered))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert text in strings
    assert f"**{text}**" in strings
    assert f"{text} v0 - Tesseract Streamlit" in strings


@pytest.mark.parametrize("default", ["line one\nline two", "a\r\nb"])
def test_line_breaks_in_string_default(default: str) -> None:
    env = Environment(
        loader=FileSystemLoader(str(PACKAGE_DIR)),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = env.get_template("templates/template.j2")
    field = parse._format_field(
        "note", {"type": "string", "title": "Note", "default": default}, [], True
    )
    rendered = template.render(
        schema=[parse._input_to_jinja(field)],
        metadata={"title": "T", "version": "0", "description": "d"},
        url="http://localhost:0",
        needs_pyvista=False,
        udfs=None,
        udf_defs=None,
        test=True,
        favicon_path="icon.png",
    )
    app = AppTest.from_string(rendered, default_timeout=10)
    app.run()
    assert app.text_input(key="int.note").value == default


def test_description_from_oas(
    goodbyeworld_url: str,
    goodbyeworld_config: dict[str, str],
    zerodim_url: str,
    zerodim_apply_docstring: str,
) -> None:
    """Checks description text in web UI is pulled properly.

    The default description blurb at the top of the web UI is the
    description provided in tesseract_config.yaml. If this is missing,
    it falls back on the docstring of the apply endpoint.
    """
    # test that default uses tesseract_config.yaml
    gbw_template = parse.extract_template_data(goodbyeworld_url, None, True)
    gbw_descr = gbw_template["metadata"]["description"]
    gbw_config_descr = goodbyeworld_config["description"]
    assert gbw_descr == gbw_config_descr
    # test that fallback uses apply endpoint docstring
    zd_template = parse.extract_template_data(zerodim_url, None, True)
    zd_descr = zd_template["metadata"]["description"]
    zd_apply_docs = (
        f"Apply the Tesseract to the input data.\n\n{zerodim_apply_docstring}"
    )
    assert zd_descr == zd_apply_docs


@pytest.mark.parametrize(
    "field_type,bounds,expected",
    [
        ("integer", {"exclusiveMinimum": 0, "exclusiveMaximum": 10}, (1, 9)),
        ("integer", {"exclusiveMinimum": 0.5}, (1, None)),
        (
            "number",
            {"exclusiveMinimum": 2.0, "maximum": 6.0},
            (math.nextafter(2.0, math.inf), 6.0),
        ),
        (
            "number",
            {"minimum": 1.0, "exclusiveMaximum": 5.0},
            (1.0, math.nextafter(5.0, -math.inf)),
        ),
        ("number", {"minimum": 3.0, "exclusiveMinimum": 2.0}, (3.0, None)),
    ],
)
def test_exclusive_number_bounds(field_type, bounds, expected) -> None:
    field = parse._format_field("x", {"type": field_type, **bounds}, [], use_title=True)
    constraints = field["number_constraints"]
    assert (constraints["min_value"], constraints["max_value"]) == expected


@pytest.mark.parametrize(
    "shape,expected",
    [
        ({"type": "array", "items": {"type": "integer"}}, "array"),
        ({"type": "array", "minItems": 0, "maxItems": 0}, "number"),
        (
            {
                "type": "array",
                "prefixItems": [{"type": "integer"}],
                "minItems": 1,
                "maxItems": 1,
            },
            "array",
        ),
    ],
)
def test_array_field_type_from_shape(shape, expected) -> None:
    field_data = {
        "type": "object",
        "properties": {
            "object_type": {"type": "string", "const": "array"},
            "shape": shape,
            "dtype": {"type": "string"},
            "data": {},
        },
    }
    field = parse._format_field("x", field_data, [], use_title=True)
    assert field["type"] == expected


def _scalar_array_field(dtype: str) -> dict[str, typing.Any]:
    return {
        "type": "object",
        "properties": {
            "object_type": {"type": "string", "const": "array"},
            "shape": {"type": "array", "minItems": 0, "maxItems": 0},
            "dtype": {"type": "string", "examples": [dtype]},
            "data": {},
        },
    }


@pytest.mark.parametrize(
    "dtype,expected",
    [
        ("float32", "number"),
        ("int32", "integer"),
        ("uint8", "integer"),
        ("bool", "boolean"),
    ],
)
def test_scalar_field_type_from_dtype(dtype, expected) -> None:
    field = parse._format_field("x", _scalar_array_field(dtype), [], use_title=True)
    assert field["type"] == expected


def test_scalar_int_and_bool_widgets() -> None:
    env = Environment(
        loader=FileSystemLoader(str(PACKAGE_DIR)),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = env.get_template("templates/template.j2")
    schema = [
        parse._input_to_jinja(
            parse._format_field(key, _scalar_array_field(dtype), [], use_title=True)
        )
        for key, dtype in [("count", "int32"), ("flag", "bool")]
    ]
    rendered = template.render(
        schema=schema,
        metadata={"title": "T", "version": "0", "description": "d"},
        url="http://localhost:0",
        needs_pyvista=False,
        udfs=None,
        udf_defs=None,
        test=True,
        favicon_path="icon.png",
    )
    app = AppTest.from_string(rendered, default_timeout=10)
    app.run()
    count = app.number_input(key="int.count")
    assert count.proto.data_type == count.proto.DataType.INT
    assert app.checkbox(key="boolean.flag").value is False


def test_optional_fields(monkeypatch) -> None:
    """``X | None`` inputs are published as ``anyOf: [X, {"type": "null"}]``."""
    oas = {
        "info": {"title": "T", "version": "0"},
        "paths": {"/apply": {"post": {"description": "d"}}},
        "components": {
            "schemas": {
                "Apply_InputSchema": {
                    "type": "object",
                    "required": ["name", "options"],
                    "properties": {
                        "name": {"type": "string", "title": "Name"},
                        "age": {
                            "anyOf": [
                                {"type": "integer", "minimum": 0.0},
                                {"type": "null"},
                            ],
                            "title": "Age",
                            "description": "In years.",
                            "default": 7,
                        },
                        "scale": {
                            "anyOf": [_scalar_array_field("float32"), {"type": "null"}],
                            "title": "Scale",
                        },
                        "nickname": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "title": "Nickname",
                            "default": None,
                        },
                        "hobby": {
                            "anyOf": [
                                {"$ref": "#/components/schemas/Apply_Hobby"},
                                {"type": "null"},
                            ],
                        },
                        "options": {"$ref": "#/components/schemas/Apply_Options"},
                    },
                },
                "Apply_Options": {
                    "type": "object",
                    "properties": {
                        "tag": {"type": "string", "title": "Tag", "default": ""}
                    },
                },
                "Apply_Hobby": {
                    "type": "object",
                    "required": ["name"],
                    "properties": {"name": {"type": "string", "title": "Name"}},
                    "title": "Hobby",
                },
            }
        },
    }
    _, schema = parse._parse_tesseract_oas(orjson.dumps(oas))
    assert [(field["key"], field["type"]) for field in schema] == [
        ("name", "string"),
        ("age", "integer"),
        ("scale", "number"),
        ("nickname", "string"),
        ("hobby", "composite"),
        ("hobby.name", "string"),
        ("options", "composite"),
        ("options.tag", "string"),
    ]
    assert schema[1]["number_constraints"]["min_value"] == 0
    # the field's own title, description and default survive the unwrap
    assert schema[1]["title"] == "Age"
    assert schema[1]["description"] == "In years."
    assert schema[1]["default"] == 7
    env = Environment(
        loader=FileSystemLoader(str(PACKAGE_DIR)),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = env.get_template("templates/template.j2")
    rendered = template.render(
        schema=schema,
        metadata={"title": "T", "version": "0", "description": "d"},
        url="http://localhost:0",
        needs_pyvista=False,
        udfs=None,
        udf_defs=None,
        test=True,
        favicon_path="icon.png",
    )
    sent = []

    class FakeTesseract:
        def apply(self, inputs):
            sent.append(inputs)
            return {}

    monkeypatch.setattr(
        tesseract_core.Tesseract,
        "from_url",
        classmethod(lambda cls, url: contextlib.nullcontext(FakeTesseract())),
    )
    app = AppTest.from_string(rendered, default_timeout=10)
    app.run()
    app.text_input(key="int.name").input("Ada")
    app.number_input(key="int.age").set_value(3)
    app.text_input(key="int.hobby.name").input("chess")
    app.button[0].click().run()
    assert not app.exception
    assert sent == [
        {"name": "Ada", "age": 3, "hobby": {"name": "chess"}, "options": {}}
    ]
