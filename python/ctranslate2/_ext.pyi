from __future__ import annotations

from typing import ClassVar, Literal, SupportsIndex, SupportsInt

_NativeInteger = SupportsInt | SupportsIndex

class DataType:
    float32: ClassVar[DataType]
    float16: ClassVar[DataType]
    bfloat16: ClassVar[DataType]
    int8: ClassVar[DataType]
    int16: ClassVar[DataType]
    int32: ClassVar[DataType]
    __members__: ClassVar[dict[str, DataType]]
    def __init__(self, value: _NativeInteger) -> None: ...
    @property
    def name(
        self,
    ) -> Literal["float32", "float16", "bfloat16", "int8", "int16", "int32", "???"]: ...
    @property
    def value(self) -> int: ...
    def __int__(self) -> int: ...
    def __index__(self) -> int: ...

class Device:
    cpu: ClassVar[Device]
    cuda: ClassVar[Device]
    mps: ClassVar[Device]
    __members__: ClassVar[dict[str, Device]]
    def __init__(self, value: _NativeInteger) -> None: ...
    @property
    def name(self) -> Literal["cpu", "cuda", "mps", "???"]: ...
    @property
    def value(self) -> int: ...
    def __int__(self) -> int: ...
    def __index__(self) -> int: ...

class LogLevel:
    Off: ClassVar[LogLevel]
    Critical: ClassVar[LogLevel]
    Error: ClassVar[LogLevel]
    Warning: ClassVar[LogLevel]
    Info: ClassVar[LogLevel]
    Debug: ClassVar[LogLevel]
    Trace: ClassVar[LogLevel]
    __members__: ClassVar[dict[str, LogLevel]]
    def __init__(self, value: _NativeInteger) -> None: ...
    @property
    def name(
        self,
    ) -> Literal[
        "Off", "Critical", "Error", "Warning", "Info", "Debug", "Trace", "???"
    ]: ...
    @property
    def value(self) -> int: ...
    def __int__(self) -> int: ...
    def __index__(self) -> int: ...

Off: LogLevel
Critical: LogLevel
Error: LogLevel
Warning: LogLevel
Info: LogLevel
Debug: LogLevel
Trace: LogLevel
