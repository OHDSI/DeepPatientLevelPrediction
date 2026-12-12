# PyTorch Module

The `torch` module object is the equivalent of
`reticulate::import("torch")` and is provided mainly as a convenience.
Accessing the module initializes Python and requires the Python
dependencies listed in `SystemRequirements` in the package `DESCRIPTION`
file.

## Format

An object of class `python.builtin.module`

## Value

The `torch` Python module (`python.builtin.module`).

## Examples

``` r
if (FALSE) { # reticulate::py_available(initialize = FALSE) && reticulate::py_module_available("torch")
# Requires the Python dependencies described in vignette("Installing").
torch$randn(10L)
}
```
