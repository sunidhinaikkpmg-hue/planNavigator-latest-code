from app.utils.logger import get_logger

_logger = get_logger()


def log_info(message: str) -> None:
    _logger.info(message)


def log_error(message: str) -> None:
    _logger.error(message)


def log_warning(message: str) -> None:
    _logger.warning(message)


def log_debug(message: str) -> None:
    _logger.debug(message)
