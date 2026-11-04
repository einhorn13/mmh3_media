class MMH3Error(Exception):
    """Base error for MMH3_MEDIA."""


class MMH3FormatError(MMH3Error):
    """Archive/manifest is invalid or unsafe."""


class MMH3ResourceError(MMH3Error):
    """Resource selection, type, or payload is invalid."""


class MMH3IntegrityError(MMH3Error):
    """A checksum or size verification failed."""


# Raised by malformed manifests, descriptors or runtime contracts. Diagnostics and
# best-effort fingerprints report these instead of crashing; anything else is a bug.
DATA_ERRORS: tuple[type[Exception], ...] = (MMH3Error, KeyError, TypeError, ValueError)
