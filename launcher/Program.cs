using System;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Windows.Forms;

[assembly: AssemblyTitle("RoboWarehouse Studio")]
[assembly: AssemblyDescription("Launch the RoboWarehouse Studio workcell simulator")]
[assembly: AssemblyProduct("RoboWarehouse Studio")]

internal static class Program
{
    private const string AppName = "RoboWarehouse Studio";

    [STAThread]
    private static int Main()
    {
        string folder = AppDomain.CurrentDomain.BaseDirectory;
        if (!File.Exists(Path.Combine(folder, "app.py")))
        {
            return ShowError("Extract the entire ZIP into one folder, then open RoboWarehouse Studio from that folder.");
        }

        var interpreters = new[]
        {
            new ProcessStartInfo(Path.Combine(folder, ".venv", "Scripts", "python.exe")),
            new ProcessStartInfo("python.exe"),
            new ProcessStartInfo("py.exe", "-3")
        };

        foreach (ProcessStartInfo python in interpreters)
        {
            python.WorkingDirectory = folder;
            python.UseShellExecute = false;
            python.CreateNoWindow = true;
            if (SupportsRequiredPython(python))
            {
                return RunApp(python);
            }
        }

        return ShowError("Install Python 3.10 or newer with Tk support, then install the requirements listed in README.md.");
    }

    private static bool SupportsRequiredPython(ProcessStartInfo python)
    {
        string interpreterArguments = python.Arguments;
        python.Arguments = (interpreterArguments + " -c \"import sys; sys.exit(sys.version_info < (3, 10))\"").TrimStart();
        try
        {
            using (Process probe = Process.Start(python))
            {
                probe.WaitForExit();
                return probe.ExitCode == 0;
            }
        }
        catch (Win32Exception)
        {
            return false;
        }
        finally
        {
            python.Arguments = interpreterArguments;
        }
    }

    private static int RunApp(ProcessStartInfo python)
    {
        python.Arguments = (python.Arguments + " app.py").TrimStart();
        python.RedirectStandardError = true;
        try
        {
            using (Process app = Process.Start(python))
            {
                string errors = app.StandardError.ReadToEnd().Trim();
                app.WaitForExit();
                if (app.ExitCode == 0)
                {
                    return 0;
                }

                return ShowError("The simulator exited with an error. Check the Python setup in README.md.\n\n" + errors);
            }
        }
        catch (Win32Exception error)
        {
            return ShowError(error.Message);
        }
    }

    private static int ShowError(string message)
    {
        MessageBox.Show(message, AppName, MessageBoxButtons.OK, MessageBoxIcon.Error);
        return 1;
    }
}
