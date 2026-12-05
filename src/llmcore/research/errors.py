"""Errors raised by the host-native research pipeline."""


class ResearchError(Exception):
    """Base class for failures that may be reported to a research caller."""


class URLNotPermitted(ResearchError):
    """The public fetch policy rejected a URL or its destination."""


class RetrievalError(ResearchError):
    """The origin response could not be retained as research evidence."""


class DeadlineExceeded(RetrievalError):
    """The associated retrieval deadline elapsed."""


class RobotsDisallowed(RetrievalError):
    """The origin's crawling policy denied this request."""


class AccessGated(RetrievalError):
    """The origin withheld access."""


class ResearchIntegrityError(ResearchError):
    """A stored record or its content failed integrity verification."""


class UnsupportedContentError(ResearchError):
    """The content could not be handled by the selected extraction path."""


class SearchRouteNotPermitted(ResearchError):
    """The proposed discovery route has no valid operator admission."""
