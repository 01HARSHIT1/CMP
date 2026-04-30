from fastapi import HTTPException


def model_load_error(detail: str) -> HTTPException:
    return HTTPException(
        status_code=503,
        detail={
            "error": "model_load_failed",
            "message": detail,
        },
    )


def generation_error(detail: str) -> HTTPException:
    return HTTPException(
        status_code=500,
        detail={
            "error": "generation_failed",
            "message": detail,
        },
    )


def training_error(detail: str) -> HTTPException:
    return HTTPException(
        status_code=500,
        detail={
            "error": "training_failed",
            "message": detail,
        },
    )
