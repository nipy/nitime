.. _how-to-release:

=================
Releasing Nitime
=================

The ``Build`` workflow builds and checks the release distributions. A tag push
runs the publishing jobs after those checks succeed.

#. Update the release notes in :file:`doc/whatsnew/` and merge the release commit.

#. Create an annotated tag on that commit and push the tag. Replace ``x.y.z``
   with the release version. The package version is derived from the tag.

   .. code-block:: console

      git tag -a x.y.z -m "Release x.y.z"
      git push origin x.y.z

#. Check the ``publish`` job in GitHub Actions. This job publishes the checked
   wheels and source distribution to PyPI through the ``Package deployment``
   environment.

#. After PyPI publication succeeds, the ``Publish GitHub release`` job creates
   a release for the same tag with generated release notes and the checked
   distributions attached. Verify both the PyPI and GitHub release pages.
