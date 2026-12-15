"""Parsing module for ``tesseract-streamlit``.

Utilities for parsing and formatting inputs to be injected into the
Streamlit template.

Routines here handle both the OpenAPI Specification generated for a
Tesseract, and functions passed into the user-defined functions module.
Each are then parsed and formatted into string descriptions, and
structured with lists and dictionaries, for easy injection in the
Streamlit Jinja template.

The object to be passed to the Jinja template is an instance of
``TemplateData``, which may be created using the only entry-point to
this module: ``extract_template_data()``.

All other members are private or ``TypedDict`` definitions.
"""

import copy
import importlib.util
import inspect
import math
import sys
import typing
import warnings
from pathlib import Path
from typing import NotRequired

import orjson
import pyvista as pv
import requests
from tesseract_core.sdk import schema_tree

__all__ = [
    "FuncDescription",
    "JinjaField",
    "TemplateData",
    "TesseractMetadata",
    "UdfRegister",
    "UserDefinedFunctionError",
    "UserDefinedFunctionWarning",
    "extract_template_data",
]


class FuncDescription(typing.TypedDict):
    """Represents a brief summary of a Python function.

    Stores the function's name, the first line of its docstring as the
    title, and the remaining docstring content as documentation.

    This is used in the Streamlit template to inject the functions into
    the app, and annotate their plot outputs with the title and docs
    the user provides.

    backend identifies which plotting library is supported.
    "builtin" indicates that support is provided by Streamlit natively.
    """

    name: str
    title: str
    docs: str
    backend: typing.Literal["builtin", "pyvista"]


class UserDefinedFunctionError(Exception):
    """Exception for invalid user defined functions."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


class UserDefinedFunctionWarning(Warning):
    """Warning for user defined functions."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


def _describe_func(func: typing.Callable[..., typing.Any]) -> FuncDescription:
    """Create ``FuncDescription`` instance from a function directly.

    Extracts the function name, the first line of the docstring as a
    title, and the remainder of the docstring as the detailed
    documentation.

    Args:
        func: The function to inspect.

    Returns:
        ``FuncDescription`` instance containing extracted metadata.
    """
    return_type = inspect.signature(func).return_annotation
    backend = "pyvista" if return_type is pv.Plotter else "builtin"
    func_name = func.__name__
    if (docstring := inspect.getdoc(func)) is None:
        warnings.warn(
            (
                f"Function '{func_name}' does not have a docstring. Plot "
                "title and descriptions will be populated with empty strings."
            ),
            UserDefinedFunctionWarning,
            stacklevel=2,
        )
        docstring = ""
    title, _, docs = docstring.partition("\n")
    return FuncDescription(
        name=func_name,
        title=title,
        docs=docs.strip(),
        backend=backend,
    )


class UdfRegister(typing.TypedDict):
    """Stores the user-defined function descriptions as a register.

    Each kind of function is stored in its own list, based on what
    parameter it takes. If it takes Tesseract inputs as a parameter,
    it is stored in the list under the 'inputs' key. Likewise for
    Tesseract outputs. If it takes both inputs and outputs, it's stored
    under 'both'.

    This register is passed for injection into the Streamlit app
    template. Storing the functions by the parameters they take enables
    them to be passed the correct parameters in the generated app.
    """

    inputs: list[FuncDescription]
    outputs: list[FuncDescription]
    both: list[FuncDescription]


def _register_udfs(file_path: Path) -> UdfRegister:
    """Populates a ``UdfRegister`` with user-defined plotting functions.

    Args:
        file_path: Location on disk of the user-provided module of
            plotting functions.

    Returns:
        Descriptions of the functions defined under ``file_path``,
        separated into whether they visualise inputs, outputs, or both.
    """
    udf_register = UdfRegister(inputs=[], outputs=[], both=[])
    module_name = file_path.stem

    spec = importlib.util.spec_from_file_location(module_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)

    functions = (
        func
        for name, func in inspect.getmembers(mod, inspect.isfunction)
        if (inspect.getmodule(func) == mod) and (not name.startswith("_"))
    )

    for func in functions:
        args = inspect.getfullargspec(func).args
        if args == ["inputs"]:
            takes = "inputs"
        elif args == ["outputs"]:
            takes = "outputs"
        elif set(args) == {"inputs", "outputs"}:
            takes = "both"
        else:
            raise UserDefinedFunctionError(
                "Function signature must take parameters of 'inputs' and / or "
                f"'outputs'. {func.__name__} has parameters {args}. "
                "Please review this function and try again."
            )
        udf_register[takes].append(_describe_func(func))

    return udf_register


def _is_scalar(node: schema_tree.ArraySchema) -> bool:
    """Whether an array input is 0-dimensional, so the Tesseract expects a scalar.

    Older tesseract-core versions write a scalar's shape as ``items`` with
    ``maxItems: 0``, which ``schema_tree`` reads as an array of any rank.
    """
    shape_schema = node.schema.get("properties", {}).get("shape", {})
    return node.shape == () or shape_schema.get("maxItems") == 0


def _scalar_type(dtype: str | None) -> str:
    """Maps the declared dtype of a 0-d array onto a primitive field type.

    Array dtypes in a Tesseract ``InputSchema`` may be used without
    being wrapped in an Array generic, *eg.* ``Float32``, rather
    than ``Array[Float32]``. These are arrays in the OpenAPI
    Specification with shape ``()``, but the Tesseract expects a scalar.

    Args:
        dtype: The dtype the array schema declares, or ``None`` if it
            accepts any dtype.

    Returns:
        "boolean", "integer", or "number".
    """
    if dtype == "bool":
        return "boolean"
    if isinstance(dtype, str) and dtype.startswith(("int", "uint")):
        return "integer"
    return "number"


class NumberConstraints(typing.TypedDict):
    """Container for constraints on scalar numeric values."""

    min_value: NotRequired[float]
    max_value: NotRequired[float]
    step: NotRequired[float]


class _InputField(typing.TypedDict):
    """Simplified schema for an input field in the Streamlit template.

    In order to be rendered, an input needs a type (number, array, etc),
    title, description, and list of ancestors (for nested schemas).
    """

    type: str
    title: str
    description: str
    ancestors: list[str]
    required: bool
    default: NotRequired[typing.Any]
    number_constraints: NumberConstraints


def _number_constraints(
    field_data: dict[str, typing.Any], is_integer: bool
) -> NumberConstraints:
    """Maps OAS bounds onto the inclusive bounds ``st.number_input`` accepts.

    Strict bounds (``exclusiveMinimum`` / ``exclusiveMaximum``, from pydantic's
    ``gt`` / ``lt``) become the nearest value inside them: the next integer for
    integer fields, the next representable float otherwise.
    """
    min_value = field_data.get("minimum", None)
    max_value = field_data.get("maximum", None)
    if "exclusiveMinimum" in field_data:
        bound = field_data["exclusiveMinimum"]
        strict = (
            math.floor(bound) + 1 if is_integer else math.nextafter(bound, math.inf)
        )
        min_value = strict if min_value is None else max(min_value, strict)
    if "exclusiveMaximum" in field_data:
        bound = field_data["exclusiveMaximum"]
        strict = (
            math.ceil(bound) - 1 if is_integer else math.nextafter(bound, -math.inf)
        )
        max_value = strict if max_value is None else min(max_value, strict)
    return {
        "min_value": min_value,
        "max_value": max_value,
        "step": field_data.get("multipleOf", None),
    }


def _key_to_title(key: str) -> str:
    """Formats an OAS key to a title for the web UI."""
    return key.replace("_", " ").title()


def _field_data(
    raw: dict[str, typing.Any], node: schema_tree.SchemaNode
) -> dict[str, typing.Any]:
    """The schema of a field, with any ``$ref`` (or ``allOf``) inlined.

    ``schema_tree`` keeps the schema it parsed each node from, but for a
    ``$ref`` that is the referenced schema, without the keys next to the
    ``$ref`` in the field itself. Those are merged in, and the referenced
    schema's own keys take precedence.
    """
    if node.schema is raw:
        return raw
    outer = {key: val for key, val in raw.items() if key not in ("$ref", "allOf")}
    return {**outer, **node.schema}


def _unwrap_optional(
    node: schema_tree.SchemaNode, field_data: dict[str, typing.Any]
) -> tuple[schema_tree.SchemaNode, dict[str, typing.Any]]:
    """Replaces ``anyOf: [X, {"type": "null"}]`` (``X | None``) with ``X``.

    The field's own keys (title, description, default) take precedence
    over those of ``X``.
    """
    if not isinstance(node, schema_tree.UnionSchema) or len(node.members) != 2:
        return node, field_data
    non_null = [
        member
        for member in node.members
        if not (isinstance(member, schema_tree.ScalarSchema) and member.type == "null")
    ]
    if len(non_null) != 1:
        return node, field_data
    outer = {key: val for key, val in field_data.items() if key != "anyOf"}
    return non_null[0], {**non_null[0].schema, **outer}


def _format_field(
    field_key: str,
    field_data: dict[str, typing.Any],
    ancestors: list[str],
    use_title: bool,
    required_keys: typing.Collection[str] | None = None,
    node: schema_tree.SchemaNode | None = None,
) -> _InputField:
    """Formats a node of the OAS tree representing an input field.

    Args:
        field_key: key of the node in the OAS tree.
        field_data: dictionary of data representing the field.
        ancestors: ordered list of ancestors in which the field is
            nested.
        use_title: whether to use the OAS formatted title, or the
            field_key.
        required_keys: field keys that are required by the parent
            schema. If ``None``, no fields are marked required.
        node: the field's parsed schema. Parsed from ``field_data`` if
            not given, which then must not contain a ``$ref``.

    Returns:
        Formatted input field data.
    """
    if node is None:
        node = schema_tree.parse(field_data)
    is_required = field_key in (required_keys or set())
    field = _InputField(
        type=field_data.get("type"),
        title=field_data.get("title", field_key) if use_title else field_key,
        description=field_data.get("description", None),
        ancestors=[*ancestors, field_key],
        required=is_required,
    )

    if isinstance(node, schema_tree.ArraySchema):
        field["title"] = _key_to_title(field_key) if use_title else field_key
        data_type = "array"
        if _is_scalar(node):
            data_type = _scalar_type(node.dtype)
            field["default"] = field_data.get("default", None)
            if data_type != "boolean":
                field["number_constraints"] = _number_constraints(
                    field_data, is_integer=data_type == "integer"
                )
        field["type"] = data_type
        return field
    if isinstance(node, schema_tree.ObjectSchema) and "properties" in node.schema:
        field["title"] = _key_to_title(field_key) if use_title else field_key
        field["type"] = "composite"
        return field
    # a Python primitive type, or a dict or list given as JSON
    field["type"] = field_data["type"]
    if field["type"] != "object":
        default_val = field_data.get("default", None)
        if (field_data["type"] == "string") and (default_val is None):
            default_val = ""
        field["default"] = default_val
        if field_data["type"] in ("number", "integer"):
            field["number_constraints"] = _number_constraints(
                field_data, is_integer=field_data["type"] == "integer"
            )
    return field


def _simplify_schema(
    schema_node: schema_tree.ObjectSchema,
    ancestors: list[str] | None = None,
    use_title: bool = True,
) -> list[_InputField]:
    """Returns a flat simplified representation of the ``InputSchema``.

    The parsed ``InputSchema`` is visited recursively to accumulate
    ``_InputField`` descriptions of each input field required by the
    Tesseract. These are accumulated in a list, and have no nested
    structure, for ease-of-use in the Streamlit template.

    Nesting is removed by instead creating a list of ancestors for each
    field. This lists each schema below which the input was nested in.

    ``_InputField`` instances may have a "type" of "composite",
    indicating that they aren't inputs at all, but instead get rendered
    as containers in the Streamlit web UI.

    Args:
        schema_node: The parsed model whose fields we collect.
        ancestors: Ancestors which the model is nested beneath,
            *eg.* the names of the parent schemas, in order.
        use_title: Sets whether to use the OAS generated title. These
            are the parameter names, with spaces instead of underscores,
            and capitalised. If False, will use the parameter name
            without formatting. Default is True.

    Returns:
        List of ``_InputField`` instances, describing the structure of
        the inputs for the Streamlit app.
    """
    ancestors = ancestors or []
    raw_properties = schema_node.schema.get("properties", {})
    accum: list[_InputField] = []
    for child_key, child_node in schema_node.properties.items():
        child_data = _field_data(raw_properties[child_key], child_node)
        child_node, child_data = _unwrap_optional(child_node, child_data)
        field = _format_field(
            child_key,
            child_data,
            ancestors,
            use_title,
            schema_node.required,
            node=child_node,
        )
        accum.append(field)
        if field["type"] == "composite":
            accum.extend(_simplify_schema(child_node, field["ancestors"], use_title))
    return accum


def _input_schema(oas: dict[str, typing.Any]) -> schema_tree.ObjectSchema:
    """The Tesseract's parsed ``InputSchema``, from its OpenAPI Specification."""
    return schema_tree.parse(oas, "#/components/schemas/Apply_InputSchema")


class TesseractMetadata(typing.TypedDict):
    """Basic info about the Tesseract being interfaced.

    Title, description, and version information to be injected into the
    header of the Streamlit template.
    """

    title: str
    description: str
    version: str


class JinjaField(typing.TypedDict):
    """Input field schema preprocessed for Jinja template compatibilityping.

    Replaces "ancestors" from ``_InputField`` with "parent_container",
    "container", "uid", "stem", and "key".
    """

    parent_container: str
    container: str
    uid: str
    stem: str
    key: str
    qualified_title: str
    type: str
    description: str
    title: str
    required: bool
    default: NotRequired[typing.Any]
    number_constraints: NumberConstraints


def _input_to_jinja(field: _InputField) -> JinjaField:
    """Preprocesses field description for Streamlit Jinja template.

    Takes the minimal ``_InputField`` description of the Tesseract input
    and replaces the "ancestors" list with the formatted strings in
    ``JinjaField``. This improves compatibility with both Jinja and
    Streamlit.

    Args:
        field: The minimal Tesseract input field description.

    Returns:
        JinjaField: Expanded description for the Jinja template.
    """
    field_ = copy.deepcopy(field)
    ancestors = field_.pop("ancestors")
    uid = "_".join(ancestors)
    parent_container = "st"
    if len(ancestors) > 1:
        parent_container = "container_" + "_".join(ancestors[:-1])
    qualified_title = ".".join(_key_to_title(a) for a in ancestors)
    return JinjaField(
        parent_container=parent_container,
        container=f"container_{uid}",
        uid=uid,
        stem=ancestors[-1],
        key=".".join(ancestors),
        qualified_title=qualified_title,
        **field_,
    )


def _parse_tesseract_oas(
    oas_data: bytes, pretty_headings: bool = True
) -> tuple[TesseractMetadata, list[JinjaField]]:
    """Parses Tesseract OAS into a flat list of dictionaries.

    Parses the arbitrarily nested ``InputSchema`` of a
    Tesseract API Input Schema. This is primarily to enable a simple
    compatibility layer between Tesseract API and templating engines.

    Args:
        oas_data: the JSON data as an unparsed string.
        pretty_headings: whether to format parameter names as headings.
            Default is True.

    Returns:
        TesseractMetadata:
            Basic info regarding the Tesseract we are interfacing with.
        list[JinjaField]:
            The flattened schema describing the inputs required for the
            Tesseract.
    """
    data = orjson.loads(oas_data)
    apply_descr = data["paths"]["/apply"]["post"]["description"]
    metadata = TesseractMetadata(
        title=data["info"]["title"],
        version=data["info"]["version"],
        description=data["info"].get("description", apply_descr),
    )
    input_fields = _simplify_schema(_input_schema(data), use_title=pretty_headings)
    jinja_fields = [_input_to_jinja(field) for field in input_fields]
    return metadata, jinja_fields


def _needs_pyvista(udf_register: UdfRegister) -> bool:
    """Determines if Streamlit app needs to support PyVista."""
    for udfs in udf_register.values():
        for udf in udfs:
            if udf["backend"] == "pyvista":
                return True
    return False


class TemplateData(typing.TypedDict):
    """Schema for passing data directly to Jinja template for injection.

    The following key value pairs are:
        metadata: background information on the Tesseract instance.
        schema: structure of the input form.
        url: URI of the running Tesseract instance.
        needs_pyvista: whether to enable PyVista support for the UDFs.
        udf_defs: source code for the UDF definitions.
        udfs: register of the UDFs, sorted by their input parameters.
    """

    metadata: TesseractMetadata
    schema: list[JinjaField]
    url: str
    needs_pyvista: bool
    udf_defs: NotRequired[str]
    udfs: NotRequired[UdfRegister]


def extract_template_data(
    url: str,
    user_code: Path | None,
    pretty_headings: bool,
) -> TemplateData:
    """Formats Tesseract and user-defined function inputs for template.

    Retrieves and parses the OpenAPI specification of the running
    Tesseract. User code is also analysed. These inputs are then
    formatted and pre-processed according to the ``TemplateData`` schema
    to provide all data required to statically render the Streamlit app.

    Args:
        url: URI of the running Tesseract instance.
        user_code: path of the user-defined plotting function module.
        pretty_headings: whether to format parameters names as headings.

    Returns:
        TemplateData:
            Preprocessed data describing the Streamlit app based on the
            ``InputSchema``, ready for injection into the app template.
    """
    if "://" not in url:
        url = f"http://{url}"
    url = url.rstrip("/")
    response = requests.get(f"{url}/openapi.json")
    metadata, schema = _parse_tesseract_oas(
        response.content, pretty_headings=pretty_headings
    )
    render_kwargs = TemplateData(
        metadata=metadata,
        schema=schema,
        url=url,
        needs_pyvista=False,
    )
    if user_code is not None:
        render_kwargs["udf_defs"] = user_code.read_text()
        udf_register = _register_udfs(user_code)
        render_kwargs["udfs"] = udf_register
        render_kwargs["needs_pyvista"] = _needs_pyvista(udf_register)
    return render_kwargs
