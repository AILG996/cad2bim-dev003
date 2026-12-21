# -*- coding: utf-8 -*-
"""
CAD2BIM 工程统一异常定义。

通过语义明确的异常类，保证上游数据缺陷能够被就地拦截并清晰报告原因，
杜绝静默吞错或默认补零导致的隐性几何漂移。
"""


class Cad2BimError(Exception):
    """本工程所有业务异常的基类。"""


class MissingInputError(Cad2BimError):
    """题包缺失必需输入文件，或文件内容为空（0 字节）。"""


class DuplicateCaseKeyError(Cad2BimError):
    """检测到跨包或同包存在重复的 `pack_id:case_id` 主键。"""


class SpecValidationError(Cad2BimError):
    """题目说明 `instruction.md` 缺失必填条款（如长度单位声明）或格式无法解析。"""


class UnitConflictError(Cad2BimError):
    """DXF 文件头 `$INSUNITS` 非零单位与题规声明单位存在冲突，禁止静默猜测。"""


class AlreadyConvertedError(Cad2BimError):
    """检测到对已完成毫米换算的几何记录再次执行单位换算（幂等锁拦截）。"""


class InvalidGeometryError(Cad2BimError):
    """图元类型不匹配或坐标包含 NaN/无穷大等非法数值。"""
