
from pathlib import Path

import psutil


MIB = 1024 ** 2


class ResourceMonitor:

    @staticmethod
    def _read_file(path):
        try:
            return Path(path).read_text().strip()
        except (OSError, ValueError):
            return None

    def _container_memory(self):

        # cgroups v2
        limit = self._read_file(
            "/sys/fs/cgroup/memory.max"
        )

        usage = self._read_file(
            "/sys/fs/cgroup/memory.current"
        )

        if limit is not None and usage is not None:
            if limit.isdigit() and usage.isdigit():
                return int(limit), int(usage), "cgroup_v2"

        # cgroups v1
        limit = self._read_file(
            "/sys/fs/cgroup/memory/memory.limit_in_bytes"
        )

        usage = self._read_file(
            "/sys/fs/cgroup/memory/memory.usage_in_bytes"
        )

        if limit and usage:
            if limit.isdigit() and usage.isdigit():
                return int(limit), int(usage), "cgroup_v1"

        return None

    def snapshot(self):

        system_memory = psutil.virtual_memory()
        process = psutil.Process()

        total = system_memory.total
        available = system_memory.available
        source = "psutil"

        container = self._container_memory()

        if container is not None:

            limit, usage, cgroup_source = container

            if 0 < limit <= system_memory.total:

                total = limit

                available = min(
                    system_memory.available,
                    max(0, limit - usage)
                )

                source = cgroup_source

        used = total - available

        return {
            "memory_source": source,
            "total_ram_mib": round(total / MIB, 2),
            "available_ram_mib": round(available / MIB, 2),
            "used_ram_mib": round(used / MIB, 2),
            "ram_usage_percent": round(
                used / total * 100, 2
            ),
            "cpu_percent": psutil.cpu_percent(
                interval=0.1
            ),
            "process_rss_mib": round(
                process.memory_info().rss / MIB, 2
            )
        }


if __name__ == "__main__":

    import json

    monitor = ResourceMonitor()

    print(json.dumps(
        monitor.snapshot(),
        indent=4
    ))
